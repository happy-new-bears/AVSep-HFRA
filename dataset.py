"""Datasets."""
import csv
import os
import random

import h5py
import laion_clap
import librosa
import numpy as np
import scipy.io.wavfile
import torch
import torchvision
from PIL import Image


def _convert_image_to_rgb(image):
    return image.convert("RGB")

def transform():
    """Preprocessing transformations used in the CLIP model."""
    return torchvision.transforms.Compose(
        [
            _convert_image_to_rgb,
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize(
                (0.48145466, 0.4578275, 0.40821073),
                (0.26862954, 0.26130258, 0.27577711),
            ),
        ]
    )

class MixDataset_general(torch.utils.data.Dataset):
    """
    if precompute==True, return 512*1 frame embedding;
    if precompute_spatial==True, return 512*1 frame embedding;
    if audio_embeding==True, return 512*1 mixed audio embedding;
    if return_waveform==True, return mixed audio waveform,but will not return maginitude form
    if silent_audio==True return silent audio for optimal transportation
    """

    def __init__(
        self,
        filename,
        split,
        n_mix=2,
        audio_len=80000,
        audio_rate=16000,
        n_fft=1024,
        hop_len=256,
        win_len=1024,
        n_frames=3,
        stride_frames=1,
        img_size=224,
        fps=1,
        preprocess_func=None,
        repeat=None,
        frame_margin=None,
        # return data related
        return_waveform=True,
        precompute=False,
        h5_file_path=None,
        precompute_spatial=False,
        h5_file_path_spatial=None,
        audio_embeding=False,
        silent_audio=False,
        get_label = False
    ):
        assert split in (
            "train",
            "valid",
        ), "`split` must be one of 'train' or 'valid'."

        super().__init__()
        self.split = split
        self.n_mix = n_mix
        self.audio_len = audio_len
        self.audio_rate = audio_rate
        self.n_fft = n_fft
        self.hop_len = hop_len
        self.win_len = win_len
        self.n_frames = n_frames
        self.stride_frames = stride_frames
        self.img_size = img_size
        self.fps = fps
        self.preprocess_func = preprocess_func
        self.frame_margin = frame_margin
        self.get_label = get_label

        self.return_waveform = return_waveform
        self.precompute=precompute
        self.h5_file_path=h5_file_path
        self.precompute_spatial=precompute_spatial
        self.h5_file_path_spatial=h5_file_path_spatial
        self.audio_embeding=audio_embeding
        self.silent_audio=silent_audio

        # Compute useful numbers
        self.audio_sec = 1.0 * self.audio_len / self.audio_rate
        self.HS = self.n_fft // 2 + 1
        self.WS = (self.audio_len + 1) // self.hop_len

        # Read samples
        self.samples = []
        for row in csv.reader(open(filename, "r"), delimiter=","):
            # Skip bad rows
            if len(row) < 2:
                continue
            self.samples.append(row)

        # Check number of samples
        assert len(self.samples) > 0, "No samples found!"

        # Repeat the sample list if necessary
        if repeat is not None:
            self.samples *= repeat # repeat original info
        else:
            print('--------warning: no repetition is used! --------')

        # Open HDF5 file if precompute is enabled
        if self.precompute and self.h5_file_path.endswith(".h5"):
            self.h5_file = h5py.File(h5_file_path, 'r')
            print('--------use precompute features in --------',self.h5_file_path)

        if self.precompute_spatial and self.h5_file_path_spatial is not None:
            self.h5_file_spatial = h5py.File(h5_file_path_spatial, 'r')
            print('--------use precompute spatial features in --------',self.h5_file_path_spatial)

        if self.audio_embeding:
            self.clap_net = laion_clap.CLAP_Module(enable_fusion=False)
            self.clap_net.load_ckpt() # download the default pretrained checkpoint.
            self.clap_net.forward = self.clap_net.get_audio_embedding_from_data
            self.clap_net.eval()
            self.clap_net.to('cpu')

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        N = self.n_mix
        frames = [None] * N
        frames_spatial = [None] * N
        audios = [None] * N
        infos = [[] for _ in range(N)]
        filenames_frame = [[] for _ in range(N)]
        filenames_frame_center = [""] * N
        filenames_audio = [""] * N
        center_frames = [0] * N

        # Get the first video
        infos[0] = self.samples[idx]
        # Sample other videos
        if self.split != "train":
            random.seed(idx) # fix the other video during validation
        candidates = list(range(idx))
        candidates.extend(range(idx + 1, len(self.samples)))  # exclude idx itself
        sampled = random.sample(candidates, N - 1)
        for n in range(1, N):
            infos[n] = self.samples[sampled[n - 1]]

        # select frames
        if self.frame_margin is None:
            idx_margin = int(self.fps * 3)
        else:
            idx_margin = self.frame_margin

        for n, (filename_audio, filename_frame, total_frames) in enumerate(infos):
            if self.split == "train":
                # Randomly select a center frame, excluding the start and
                # ending n frames
                center_frameN = random.randint(
                    idx_margin + 1, int(total_frames) - idx_margin
                )
            else: # validation: select the middle frame
                center_frameN = int(total_frames) // 2
            center_frames[n] = center_frameN

            # absolute frame/audio paths
            for i in range(self.n_frames):
                    idx_offset = (i - self.n_frames // 2) * self.stride_frames
                    filenames_frame[n].append(
                        f"{filename_frame}/{center_frameN + idx_offset:06d}.jpg"
                    )
            filenames_frame_center[n] =  f"{filename_frame}/{center_frameN+ idx_offset:06d}.jpg"
            filenames_audio[n] = filename_audio

        # Load the data
        for n in range(N):
            center_time = (center_frames[n] - 0.5) / self.fps
            audios[n] = self._load_audio(filenames_audio[n], center_time)

        # Divide the waveforms by N
        for n in range(N):
            audios[n] /= N


        if self.return_waveform:
            # Compute audio mixture
            audio_mix = sum(audios)
        else:
            # Compute STFT
            spec_mix = 0
            mags = []
            for n in range(N):
                spec = librosa.stft(
                        audios[n],
                        n_fft=self.n_fft,
                        hop_length=self.hop_len,
                        win_length=self.win_len,
                )
                spec_mix += spec
                mags.append(torch.tensor(np.abs(spec)).unsqueeze(0))

            # Compute magnitude and phase mixture
            mag_mix = torch.tensor(np.abs(spec_mix)).unsqueeze(0)
            phase_mix = torch.tensor(np.angle(spec_mix)).unsqueeze(0)

        # Convert into torch tensors
        for n in range(N):
            audios[n] = torch.tensor(audios[n])

        #-------------------begin to return infos-------------------------
        ret_dict = {"infos": infos}
        if self.return_waveform:
            audio_mix = torch.tensor(audio_mix)

        if self.silent_audio: # only for ot
            mag_silent = self._load_silent_data()
            ret_dict["mag_silent"] = mag_silent

        if self.precompute and self.h5_file_path is not None:
            frames = [self._load_frames_feature(filenames_frame_center[n], int(infos[n][2])) for n in range(self.n_mix)]

            ret_dict["frames"] = frames
        else:# load original frames
            frames = self._load_frames(filenames_frame_center)
            ret_dict["frames"] = frames

        if self.precompute_spatial and self.h5_file_path_spatial is not None:
            frames_spatial = [self._load_frames_feature_spatial(filenames_frame_center[n], int(infos[n][2])) for n in range(self.n_mix)]
            ret_dict["frames_spatial"] = frames_spatial

        if self.return_waveform: # usually set false
            ret_dict["audio_mix"] = audio_mix
            ret_dict["audios"] = audios
        else:
            ret_dict["mag_mix"] = mag_mix
            ret_dict["mags"] = mags

        if self.audio_embeding:
            audio_mix = sum(audios)
            audio_mix = torch.tensor(audio_mix.clone().detach())
            audio_mix_rep = self._compute_mix_audio_rep(audio_mix)
            ret_dict["audio_mix_rep"] = audio_mix_rep


        if self.split != "train":
            ret_dict["audios"] = audios
            if not self.return_waveform:
                ret_dict["phase_mix"] = phase_mix
        if self.get_label == True:
            label_list = [None] * N
            for n in range(N):
                label_list[n] = filenames_audio[n].split("/")[-2]
            ret_dict["label"] = label_list
        return ret_dict

    def _load_silent_data(self):
        # Mean and standard deviation of the Gaussian noise
        mean = 0.001
        std_dev = 0.0001

        # Add Gaussian noise to silence
        noise = np.random.normal(mean, std_dev, self.audio_len)
        audio = np.zeros(self.audio_len, dtype=np.float32) + noise

        # Compute STFT
        spec = librosa.stft(
                        audio,
                        n_fft=self.n_fft,
                        hop_length=self.hop_len,
                        win_length=self.win_len,
                )

        # Convert to a float32 tensor
        mag = torch.tensor(np.abs(spec), dtype=torch.float32).unsqueeze(0)
        return mag

    def _compute_mix_audio_rep(self,audio_mix):
        audio_mix = audio_mix.to('cpu')
        with torch.no_grad():
            audio_mix_rep  = self.clap_net(x = audio_mix.unsqueeze(0), use_tensor=True)
        return audio_mix_rep

    def _load_frames(self, filenames):
        frames = [
            Image.open(filename).convert("RGB") for filename in filenames
        ]
        if self.preprocess_func is None:
            return torch.stack(frames)
        return torch.stack([self.preprocess_func(frame) for frame in frames])
    def _load_frames_feature(self, filename, total_frames):
        """
        Load a single precomputed feature (512-d, etc.) for the chosen frame,
        from either .h5 or .npy.
        """
        video_name = os.path.basename(os.path.dirname(filename))
        category_name = os.path.basename(os.path.dirname(os.path.dirname(filename)))
        key = f"{category_name}/{video_name}"

        # Get the frame index from the jpg name (e.g., 000123.jpg -> 123)
        number_str = int(os.path.splitext(os.path.basename(filename))[0])
        total_frames = int(total_frames)

        if self.h5_file_path.endswith("_npy"):
            # We assume each video is saved as <category>_<video_name>.npy
            # inside the directory self.h5_file_path
            npy_path = os.path.join(
                self.h5_file_path,
                f"{category_name}_{video_name}.mp4.npy"
            )
            if not os.path.exists(npy_path):
                # Some fallback logic if needed:
                # maybe they are named <category>_<video_name>.npy
                alt_path = os.path.join(self.h5_file_path, category_name+"_"+f"{video_name}.npy")
                if os.path.exists(alt_path):
                    npy_path = alt_path
                else:
                    raise FileNotFoundError(f"Could not find .npy file for key={key} at {npy_path} or {alt_path}")
            all_clip_features = np.load(npy_path)  # shape: (#frames, feat_dim)
        else:
            # HDF5 approach
            if key not in self.h5_file.keys():
                # maybe they stored as key + ".mp4"
                h5_key_alt = key + ".mp4"
                all_clip_features = self.h5_file[h5_key_alt]
            else:
                all_clip_features = self.h5_file[key]

        # Compute the clip index based on fraction of frames
        if number_str / total_frames >= 1:
            clip_idx = all_clip_features.shape[0] - 1
        elif round(number_str / total_frames * all_clip_features.shape[0]) == 0:
            clip_idx = 0
        else:
            clip_idx = round(number_str / total_frames * all_clip_features.shape[0]) - 1

        clip_feature = torch.tensor(all_clip_features[clip_idx], dtype=torch.float32)
        return clip_feature

    def _load_frames_feature_spatial(self, filenames,total_frames):
        video_name = os.path.basename(filenames.rsplit('/', 1)[0])
        category_name = os.path.basename(os.path.dirname(filenames.rsplit('/', 1)[0]))
        key = f"{category_name}/{video_name}"
        number_str = int(filenames.split('/')[-1].split('.')[0])
        all_clip_features = self.h5_file_spatial[key]
        if number_str/int(total_frames)>=1:
            clip_idx = all_clip_features.shape[0]-1 # avoid some mismatch
        elif round(number_str/int(total_frames)* all_clip_features.shape[0]) == 0:
            clip_idx = 0
        else:
            clip_idx = round(number_str/int(total_frames)* all_clip_features.shape[0])-1
        clip_feature_spatial = torch.tensor(all_clip_features[clip_idx,:])
        return clip_feature_spatial


    def _load_audio(self, filename, center_time):
        # Initialize an empty audio array
        audio = np.zeros(self.audio_len, dtype=np.float32)

        # Load the audio
        rate, audio_raw = scipy.io.wavfile.read(filename)

        audio_raw = torch.tensor(audio_raw / -np.iinfo(np.int16).min)
        # Check sampling rate
        assert rate == self.audio_rate, (
            f"Found an unexpected sampling rate of {rate} for {filename} "
            f"(expected {self.audio_rate})"
        )

        # Repeat if audio is too short
        if audio_raw.shape[0] < rate * self.audio_sec:
            repeats = int(rate * self.audio_sec / audio_raw.shape[0]) + 1
            audio_raw = np.tile(audio_raw, repeats)

        # Crop N seconds
        len_raw = audio_raw.shape[0]
        center = int(center_time * self.audio_rate)
        start = max(0, center - self.audio_len // 2)
        end = min(len_raw, center + self.audio_len // 2)
        audio[(self.audio_len // 2 - (center - start)) : (self.audio_len // 2 + (end - center))] = audio_raw[start:end]

        # Randomize the volume for training
        if self.split == "train":
            audio *= random.random() + 0.5  # 0.5-1.5

        # Clip the audio to [-1, 1]
        audio = np.clip(audio, -1, 1)
        return audio

    def __del__(self):
        """ Ensure the HDF5 file is closed when the dataset is destroyed """
        for name in ("h5_file", "h5_file_spatial"):
            h5_file = getattr(self, name, None)
            if h5_file is not None:
                h5_file.close()
