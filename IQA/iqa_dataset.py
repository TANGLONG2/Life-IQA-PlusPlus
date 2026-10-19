import csv
import os
import pandas as pd
import numpy as np
from scipy import io
import torch.utils.data as data
from PIL import Image
import os
import random
from pathlib import Path

import pandas as pd
from PIL import Image

import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
from torchvision import transforms
from torchvision.transforms import InterpolationMode


def getTIDFileName(path, suffix):
    filename = []
    f_list = os.listdir(path)
    for i in f_list:
        if suffix.find(os.path.splitext(i)[1]) != -1:
            filename.append(i[1:3])
    return filename







import re




class CSIQ_V2_Dataset(data.Dataset):
    def __init__(self, root, index, patch_num, transform=None):

        refpath = os.path.join(root, "src_imgs")
        refname = getFileName(refpath, ".png")
        txtpath = os.path.join(root, "csiq_label.txt")

        imgnames = []
        target = []
        refnames_all = []
        dist_types_all = []

        with open(txtpath, "r") as fh:
            for line in fh:
                words = line.strip().split()

                img_name = words[0]
                score = words[1]

                imgnames.append(img_name)
                target.append(score)

                # ================================
                # 从文件名中解析参考图像名和失真类型
                # 例如 aerial_city.AWGN.1.png
                # ref_name  = aerial_city.png
                # dist_type = AWGN
                # ================================
                ref_name, dist_type = self.parse_csiq_name(img_name)

                refnames_all.append(ref_name)
                dist_types_all.append(dist_type)

        labels = np.array(target).astype(np.float32)
        refnames_all = np.array(refnames_all)
        dist_types_all = np.array(dist_types_all)

        # ================================
        # 建立失真类型到类别编号的映射
        # 例如 AWGN -> 0, GBLUR -> 1 ...
        # 注意：这里用完整 label 文件建立映射，
        # train/test 分开初始化时也能保持一致
        # ================================
        dist_type_list = sorted(list(set(dist_types_all.tolist())))
        self.dist2id = {name: idx for idx, name in enumerate(dist_type_list)}
        self.id2dist = {idx: name for name, idx in self.dist2id.items()}

        sample = []

        for i, item in enumerate(index):
            train_sel = refname[index[i]] == refnames_all
            train_sel = np.where(train_sel == True)
            train_sel = train_sel[0].tolist()

            for j, item in enumerate(train_sel):
                dist_type = dist_types_all[item]
                dist_label = self.dist2id[dist_type]

                for aug in range(patch_num):
                    sample.append(
                        (
                            os.path.join(root, "dst_imgs_all", imgnames[item]),
                            labels[item],
                            dist_label,
                        )
                    )

        self.samples = sample
        self.transform = transform

        print("CSIQ distortion type mapping:", self.dist2id)

    def parse_csiq_name(self, img_name):
        """
        Parse CSIQ distorted image name.

        Example:
            aerial_city.AWGN.1.png

        Returns:
            ref_name: aerial_city.png
            dist_type: AWGN
        """

        stem = os.path.splitext(img_name)[0]
        parts = stem.split(".")

        # parts[-1] 是失真等级，比如 1,2,3,4,5
        # parts[-2] 是失真类型，比如 AWGN
        dist_type = parts[-2]

        # 前面的部分是参考图像名
        ref_base = ".".join(parts[:-2])
        ref_name = ref_base + ".png"

        return ref_name, dist_type

    def _load_image(self, path):
        try:
            im = Image.open(path).convert("RGB")
        except:
            print("ERROR IMG LOADED: ", path)
            random_img = np.random.rand(224, 224, 3) * 255
            im = Image.fromarray(np.uint8(random_img))
        return im

    def __getitem__(self, index):
        """
        Returns:
            sample: image tensor
            target: IQA score
            dist_label: distortion type label
        """

        path, target, dist_label = self.samples[index]

        sample = self._load_image(path)

        if self.transform is not None:
            sample = self.transform(sample)

        return sample, target, dist_label

    def __len__(self):
        length = len(self.samples)
        return length


# class LIVE_V2_Dataset(data.Dataset):
#     def __init__(self, root, index, patch_num, transform=None):

#         refpath = os.path.join(root, "refimgs")
#         refname = getFileName(refpath, ".bmp")

#         # 固定失真类型映射，保证 train/test 初始化时类别编号一致
#         self.dist2id = {
#             "jp2k": 0,
#             "jpeg": 1,
#             "wn": 2,
#             "gblur": 3,
#             "fastfading": 4,
#         }

#         self.id2dist = {v: k for k, v in self.dist2id.items()}

#         jp2kroot = os.path.join(root, "jp2k")
#         jp2kname = self.getDistortionTypeFileName(jp2kroot, 227)
#         jp2k_label = [self.dist2id["jp2k"]] * len(jp2kname)

#         jpegroot = os.path.join(root, "jpeg")
#         jpegname = self.getDistortionTypeFileName(jpegroot, 233)
#         jpeg_label = [self.dist2id["jpeg"]] * len(jpegname)

#         wnroot = os.path.join(root, "wn")
#         wnname = self.getDistortionTypeFileName(wnroot, 174)
#         wn_label = [self.dist2id["wn"]] * len(wnname)

#         gblurroot = os.path.join(root, "gblur")
#         gblurname = self.getDistortionTypeFileName(gblurroot, 174)
#         gblur_label = [self.dist2id["gblur"]] * len(gblurname)

#         fastfadingroot = os.path.join(root, "fastfading")
#         fastfadingname = self.getDistortionTypeFileName(fastfadingroot, 174)
#         fastfading_label = [self.dist2id["fastfading"]] * len(fastfadingname)

#         # 图像路径顺序必须和 dmos 里的标签顺序一致
#         imgpath = jp2kname + jpegname + wnname + gblurname + fastfadingname

#         # 失真类型标签顺序必须和 imgpath 完全一致
#         dist_labels_all = (
#             jp2k_label
#             + jpeg_label
#             + wn_label
#             + gblur_label
#             + fastfading_label
#         )

#         dmos = io.loadmat(os.path.join(root, "dmos_realigned.mat"))
#         labels = dmos["dmos_new"].astype(np.float32)

#         orgs = dmos["orgs"]

#         refnames_all = io.loadmat(os.path.join(root, "refnames_all.mat"))
#         refnames_all = refnames_all["refnames_all"]

#         refname.sort()

#         sample = []

#         for i in range(0, len(index)):
#             train_sel = refname[index[i]] == refnames_all
#             train_sel = train_sel * ~orgs.astype(np.bool_)
#             train_sel = np.where(train_sel == True)
#             train_sel = train_sel[1].tolist()

#             for j, item in enumerate(train_sel):
#                 for aug in range(patch_num):
#                     sample.append(
#                         (
#                             imgpath[item],
#                             labels[0][item],
#                             dist_labels_all[item],
#                         )
#                     )

#         self.samples = sample
#         self.transform = transform

#         print("LIVE distortion type mapping:", self.dist2id)

#     def _load_image(self, path):
#         try:
#             im = Image.open(path).convert("RGB")
#         except:
#             print("ERROR IMG LOADED: ", path)
#             random_img = np.random.rand(224, 224, 3) * 255
#             im = Image.fromarray(np.uint8(random_img))
#         return im

#     def __getitem__(self, index):
#         """
#         Returns:
#             sample: image tensor
#             target: DMOS score
#             dist_label: distortion type label
#         """

#         path, target, dist_label = self.samples[index]

#         sample = self._load_image(path)

#         if self.transform is not None:
#             sample = self.transform(sample)

#         return sample, target, dist_label

#     def __len__(self):
#         length = len(self.samples)
#         return length

#     def getDistortionTypeFileName(self, path, num):
#         filename = []
#         index = 1

#         for i in range(0, num):
#             name = "%s%s%s" % ("img", str(index), ".bmp")
#             filename.append(os.path.join(path, name))
#             index = index + 1

#         return filename


class LIVE_V2_Dataset(data.Dataset):
    def __init__(self, root, index, patch_num, transform=None):

        refpath = os.path.join(root, "refimgs")
        refname = getFileName(refpath, ".bmp")

        # 固定失真类型映射，保证 train/test 初始化时类别编号一致
        self.dist2id = {
            "jp2k": 0,
            "jpeg": 1,
            "wn": 2,
            "gblur": 3,
            "fastfading": 4,
        }

        self.id2dist = {v: k for k, v in self.dist2id.items()}

        jp2kroot = os.path.join(root, "jp2k")
        jp2kname = self.getDistortionTypeFileName(jp2kroot, 227)
        jp2k_label = [self.dist2id["jp2k"]] * len(jp2kname)

        jpegroot = os.path.join(root, "jpeg")
        jpegname = self.getDistortionTypeFileName(jpegroot, 233)
        jpeg_label = [self.dist2id["jpeg"]] * len(jpegname)

        wnroot = os.path.join(root, "wn")
        wnname = self.getDistortionTypeFileName(wnroot, 174)
        wn_label = [self.dist2id["wn"]] * len(wnname)

        gblurroot = os.path.join(root, "gblur")
        gblurname = self.getDistortionTypeFileName(gblurroot, 174)
        gblur_label = [self.dist2id["gblur"]] * len(gblurname)

        fastfadingroot = os.path.join(root, "fastfading")
        fastfadingname = self.getDistortionTypeFileName(fastfadingroot, 174)
        fastfading_label = [self.dist2id["fastfading"]] * len(fastfadingname)

        # 图像路径顺序必须和 dmos 里的标签顺序一致
        imgpath = jp2kname + jpegname + wnname + gblurname + fastfadingname

        # 失真类型标签顺序必须和 imgpath 完全一致
        dist_labels_all = (
            jp2k_label
            + jpeg_label
            + wn_label
            + gblur_label
            + fastfading_label
        )

        dmos = io.loadmat(os.path.join(root, "dmos_realigned.mat"))

        # 原始 LIVE 标签：DMOS，数值越大质量越差
        raw_dmos = dmos["dmos_new"].astype(np.float32)

        # orgs 表示原始参考图，需要排除，只用失真图像统计归一化范围
        orgs = dmos["orgs"]
        valid_mask = ~orgs.astype(np.bool_)

        dmos_min = raw_dmos[valid_mask].min()
        dmos_max = raw_dmos[valid_mask].max()

        # 转成质量分数：数值越大，图像质量越好
        norm_dmos = (raw_dmos - dmos_min) / (dmos_max - dmos_min + 1e-8)
        quality_labels = 1.0 - norm_dmos
        quality_labels = quality_labels.astype(np.float32)

        refnames_all = io.loadmat(os.path.join(root, "refnames_all.mat"))
        refnames_all = refnames_all["refnames_all"]

        refname.sort()

        sample = []

        for i in range(0, len(index)):
            train_sel = refname[index[i]] == refnames_all
            train_sel = train_sel * ~orgs.astype(np.bool_)
            train_sel = np.where(train_sel == True)
            train_sel = train_sel[1].tolist()

            for j, item in enumerate(train_sel):
                for aug in range(patch_num):
                    sample.append(
                        (
                            imgpath[item],
                            quality_labels[0][item],
                            dist_labels_all[item],
                        )
                    )

        self.samples = sample
        self.transform = transform

        print("LIVE distortion type mapping:", self.dist2id)
        print(
            "LIVE DMOS range:",
            float(dmos_min),
            float(dmos_max),
            "converted to quality score range [0, 1], larger is better."
        )

    def _load_image(self, path):
        try:
            im = Image.open(path).convert("RGB")
        except:
            print("ERROR IMG LOADED: ", path)
            random_img = np.random.rand(224, 224, 3) * 255
            im = Image.fromarray(np.uint8(random_img))
        return im

    def __getitem__(self, index):
        """
        Returns:
            sample: image tensor
            target: quality score, larger means better quality
            dist_label: distortion type label
        """

        path, target, dist_label = self.samples[index]

        sample = self._load_image(path)

        if self.transform is not None:
            sample = self.transform(sample)

        return sample, np.float32(target), int(dist_label)

    def __len__(self):
        length = len(self.samples)
        return length

    def getDistortionTypeFileName(self, path, num):
        filename = []
        index = 1

        for i in range(0, num):
            name = "%s%s%s" % ("img", str(index), ".bmp")
            filename.append(os.path.join(path, name))
            index = index + 1

        return filename

class TID2013_V2_Dataset(data.Dataset):
    def __init__(self, root, index, patch_num, transform=None):
        refpath = os.path.join(root, "reference_images")
        refname = getTIDFileName(refpath, ".bmp.BMP")

        txtpath = os.path.join(root, "mos_with_names.txt")

        imgnames = []
        target = []
        refnames_all = []
        dist_labels_all = []

        with open(txtpath, "r") as fh:
            for line in fh:
                words = line.strip().split()

                if len(words) < 2:
                    continue

                mos_score = words[0]
                img_name = words[1]

                imgnames.append(img_name)
                target.append(mos_score)

                # ============================
                # TID2013 文件名格式：
                # i01_01_1.bmp
                # i01：参考图像编号
                # 01：失真类型
                # 1 ：失真等级
                # ============================
                ref_id, dist_type_id, dist_level_id = self.parse_tid2013_name(img_name)

                refnames_all.append(ref_id)
                dist_labels_all.append(dist_type_id)

        labels = np.array(target).astype(np.float32)
        refnames_all = np.array(refnames_all)
        dist_labels_all = np.array(dist_labels_all).astype(np.int64)

        refname.sort()

        # TID2013 一共有 24 类失真，编号 0~23
        self.num_dist_types = 24
        self.dist2id = {f"{i:02d}": i - 1 for i in range(1, 25)}
        self.id2dist = {i - 1: f"{i:02d}" for i in range(1, 25)}

        sample = []

        for i, item in enumerate(index):
            train_sel = refname[index[i]] == refnames_all
            train_sel = np.where(train_sel == True)
            train_sel = train_sel[0].tolist()

            for j, item in enumerate(train_sel):
                for aug in range(patch_num):
                    sample.append(
                        (
                            os.path.join(root, "distorted_images", imgnames[item]),
                            labels[item],
                            dist_labels_all[item],
                        )
                    )

        self.samples = sample
        self.transform = transform

        print("TID2013 distortion types:", self.num_dist_types)

    def parse_tid2013_name(self, img_name):
        """
        Parse TID2013 distorted image name.

        Example:
            i01_01_1.bmp

        Returns:
            ref_id: "01"
            dist_type_id: 0~23
            dist_level_id: 0~4
        """

        name = os.path.splitext(img_name)[0]
        parts = name.split("_")

        # parts[0] = i01
        # parts[1] = 01, distortion type
        # parts[2] = 1, distortion level

        ref_id = parts[0][1:]                 # i01 -> 01
        dist_type_id = int(parts[1]) - 1      # 01~24 -> 0~23
        dist_level_id = int(parts[2]) - 1     # 1~5 -> 0~4

        return ref_id, dist_type_id, dist_level_id

    def _load_image(self, path):
        try:
            im = Image.open(path).convert("RGB")
        except:
            print("ERROR IMG LOADED: ", path)
            random_img = np.random.rand(224, 224, 3) * 255
            im = Image.fromarray(np.uint8(random_img))
        return im

    def __getitem__(self, index):
        """
        Returns:
            sample: image tensor
            target: MOS score
            dist_label: distortion type label, 0~23
        """

        path, target, dist_label = self.samples[index]

        sample = self._load_image(path)

        if self.transform is not None:
            sample = self.transform(sample)

        return sample, target, dist_label

    def __len__(self):
        length = len(self.samples)
        return length

class KADID_V2_Dataset(data.Dataset):
    def __init__(self, root, index, patch_num, transform=None):
        refpath = os.path.join(root, "reference_images")
        refname = getTIDFileName(refpath, ".png.PNG")

        imgnames = []
        target = []
        refnames_all = []
        dist_labels_all = []

        csv_file = os.path.join(root, "dmos.csv")

        with open(csv_file) as f:
            reader = csv.DictReader(f)

            for row in reader:
                img_name = row["dist_img"]
                ref_img = row["ref_img"]

                imgnames.append(img_name)

                # 原来的写法，保持不变
                # 例如 ref_img = I01.png，取 01
                refnames_all.append(ref_img[1:3])

                mos = np.array(float(row["dmos"])).astype(np.float32)
                target.append(mos)

                # ============================
                # 从失真图像文件名中解析失真类型
                # 例如：
                # I01_01_01.png
                # I01：参考图像
                # 01 ：失真类型
                # 01 ：失真等级
                # ============================
                dist_type_id, dist_level_id = self.parse_kadid_name(img_name)
                dist_labels_all.append(dist_type_id)

        labels = np.array(target).astype(np.float32)
        # KADID-10K 的 dmos.csv 虽然叫 dmos，但分数越大质量越好
        # 因此这里只做归一化，不做 1 - labels
        score_min = labels.min()
        score_max = labels.max()
        labels = (labels - score_min) / (score_max - score_min + 1e-8)
        labels = labels.astype(np.float32)

        refnames_all = np.array(refnames_all)
        dist_labels_all = np.array(dist_labels_all).astype(np.int64)
        refnames_all = np.array(refnames_all)
        dist_labels_all = np.array(dist_labels_all).astype(np.int64)

        refname.sort()

        # KADID-10K 一共有 25 类失真
        self.num_dist_types = 25
        self.dist2id = {f"{i:02d}": i - 1 for i in range(1, 26)}
        self.id2dist = {i - 1: f"{i:02d}" for i in range(1, 26)}

        sample = []

        for i, item in enumerate(index):
            train_sel = refname[index[i]] == refnames_all
            train_sel = np.where(train_sel == True)
            train_sel = train_sel[0].tolist()

            for j, item in enumerate(train_sel):
                for _ in range(patch_num):
                    sample.append(
                        (
                            os.path.join(root, "distorted_images", imgnames[item]),
                            labels[item],
                            dist_labels_all[item],
                        )
                    )

        self.samples = sample
        self.transform = transform

        print("KADID distortion types:", self.num_dist_types)

    def parse_kadid_name(self, img_name):
        """
        Parse KADID distorted image name.

        Example:
            I01_01_01.png

        Returns:
            dist_type_id: 0~24
            dist_level_id: 0~4
        """

        name = os.path.splitext(img_name)[0]
        parts = name.split("_")

        # parts[0] = I01, reference image id
        # parts[1] = 01~25, distortion type
        # parts[2] = 01~05, distortion level

        dist_type_id = int(parts[1]) - 1
        dist_level_id = int(parts[2]) - 1

        return dist_type_id, dist_level_id

    def _load_image(self, path):
        try:
            im = Image.open(path).convert("RGB")
        except:
            print("ERROR IMG LOADED: ", path)
            random_img = np.random.rand(224, 224, 3) * 255
            im = Image.fromarray(np.uint8(random_img))
        return im

    def __getitem__(self, index):
        """
        Returns:
            sample: image tensor
            target: DMOS score
            dist_label: distortion type label, 0~24
        """

        path, target, dist_label = self.samples[index]

        sample = self._load_image(path)

        if self.transform is not None:
            sample = self.transform(sample)

        return sample, target, dist_label

    def __len__(self):
        length = len(self.samples)
        return length

class CSIQ_V3_Dataset(data.Dataset):
    def __init__(
        self,
        root,
        index,
        patch_num,
        transform=None,
        mask_dir="pseudo_masks_segformer_b2",
        mask_size=None,
    ):
        refpath = os.path.join(root, "src_imgs")
        refname = getFileName(refpath, ".png")
        txtpath = os.path.join(root, "csiq_label.txt")

        self.root = root
        self.transform = transform
        self.mask_root = os.path.join(root, mask_dir)
        self.mask_size = mask_size

        imgnames = []
        target = []
        refnames_all = []
        dist_types_all = []

        with open(txtpath, "r") as fh:
            for line in fh:
                words = line.strip().split()

                img_name = words[0]
                score = words[1]

                imgnames.append(img_name)
                target.append(score)

                ref_name, dist_type = self.parse_csiq_name(img_name)

                refnames_all.append(ref_name)
                dist_types_all.append(dist_type)

        labels = np.array(target).astype(np.float32)
        refnames_all = np.array(refnames_all)
        dist_types_all = np.array(dist_types_all)

        dist_type_list = sorted(list(set(dist_types_all.tolist())))
        self.dist2id = {name: idx for idx, name in enumerate(dist_type_list)}
        self.id2dist = {idx: name for name, idx in self.dist2id.items()}

        sample = []

        for i, item in enumerate(index):
            train_sel = refname[index[i]] == refnames_all
            train_sel = np.where(train_sel == True)
            train_sel = train_sel[0].tolist()

            for j, item in enumerate(train_sel):
                dist_type = dist_types_all[item]
                dist_label = self.dist2id[dist_type]

                img_path = os.path.join(root, "dst_imgs_all", imgnames[item])

                # 关键：根据参考图像名读取对应的伪分割标签
                ref_name = refnames_all[item]
                mask_path = os.path.join(self.mask_root, ref_name)

                for aug in range(patch_num):
                    sample.append(
                        (
                            img_path,
                            labels[item],
                            dist_label,
                            mask_path,
                        )
                    )

        self.samples = sample

        print("CSIQ distortion type mapping:", self.dist2id)
        print("CSIQ pseudo mask root:", self.mask_root)

    def parse_csiq_name(self, img_name):
        """
        Example:
            aerial_city.AWGN.1.png

        Returns:
            ref_name: aerial_city.png
            dist_type: AWGN
        """

        stem = os.path.splitext(img_name)[0]
        parts = stem.split(".")

        dist_type = parts[-2]

        ref_base = ".".join(parts[:-2])
        ref_name = ref_base + ".png"

        return ref_name, dist_type

    def _load_image(self, path):
        try:
            im = Image.open(path).convert("RGB")
        except:
            print("ERROR IMG LOADED: ", path)
            random_img = np.random.rand(224, 224, 3) * 255
            im = Image.fromarray(np.uint8(random_img))
        return im

    def _load_mask(self, path):
        """
        加载 SegFormer 生成的 raw label mask。
        注意：mask 不是普通灰度图，而是类别 id 图。
        """

        if not os.path.exists(path):
            raise FileNotFoundError(f"Pseudo segmentation mask not found: {path}")

        mask = Image.open(path)

        # 不要 convert("RGB")
        # 保持单通道类别 id
        mask = mask.convert("L")

        if self.mask_size is not None:
            # mask resize 必须用 nearest，不能用 bilinear
            try:
                resample_mode = Image.Resampling.NEAREST
            except AttributeError:
                resample_mode = Image.NEAREST

            mask = mask.resize((self.mask_size, self.mask_size), resample=resample_mode)

        mask = np.array(mask).astype(np.int64)
        mask = torch.from_numpy(mask).long()

        return mask

    def __getitem__(self, index):
        """
        Returns:
            sample: image tensor
            target: IQA score
            dist_label: distortion type label
            seg_mask: pseudo semantic segmentation mask, [H, W]
        """

        path, target, dist_label, mask_path = self.samples[index]

        sample = self._load_image(path)
        seg_mask = self._load_mask(mask_path)

        if self.transform is not None:
            sample = self.transform(sample)

        return sample, target, dist_label, seg_mask

    def __len__(self):
        return len(self.samples)

class LIVEC_V2_DATASET(data.Dataset):
    def __init__(self, root, index, patch_num, transform=None):
        self.transform = transform

        imgpath = io.loadmat(os.path.join(root, "Data", "AllImages_release.mat"))
        imgpath = imgpath["AllImages_release"]
        imgpath = imgpath[7:1169]

        mos = io.loadmat(os.path.join(root, "Data", "AllMOS_release.mat"))
        labels = mos["AllMOS_release"].astype(np.float32)
        labels = labels[0][7:1169]

        score_min = labels.min()
        score_max = labels.max()
        labels = (labels - score_min) / (score_max - score_min + 1e-8)
        labels = labels.astype(np.float32)


        quality_labels = np.loadtxt(os.path.join(root, "Data", "livec_quality_labels_5bins.txt"), dtype=np.int64)
        assert len(quality_labels) == len(labels)


        sample = []

        for i, item in enumerate(index):
            img_name = imgpath[item][0][0]
            mos_score = float(labels[item])

            if quality_labels is not None:
                quality_label = int(quality_labels[item])
            else:
                quality_label = -1

            for aug in range(patch_num):
                sample.append(
                    (
                        os.path.join(root, "Images", img_name),
                        mos_score,
                        quality_label
                    )
                )

        self.samples = sample

    def __getitem__(self, index):
        img_path, target, quality_label = self.samples[index]

        image = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        target = np.array(target).astype(np.float32)
        quality_label = np.array(quality_label).astype(np.int64)

        return image, target, quality_label

    def __len__(self):
        return len(self.samples)

# class KONIQ_V2_DATASET(data.Dataset):
#     def __init__(self, root, index, patch_num, transform=None):
#         super(KONIQ_V2_DATASET, self).__init__()

#         self.data_path = root
#         imgname = []
#         mos_all = []
#         quality_all = []

#         csv_file = os.path.join(root, "koniq10k_scores_with_quality_label_5bins.csv")

#         with open(csv_file) as f:
#             reader = csv.DictReader(f)
#             for row in reader:
#                 imgname.append(row["image_name"])

#                 mos = np.array(float(row["MOS_zscore"])).astype(np.float32)
#                 mos_all.append(mos)

#                 quality_label = int(row["quality_label"])
#                 quality_all.append(quality_label)

#         sample = []
#         for _, item in enumerate(index):
#             for _ in range(patch_num):
#                 sample.append(
#                     (
#                         os.path.join(root, "1024x768", imgname[item]),
#                         mos_all[item],
#                         quality_all[item]
#                     )
#                 )

#         self.samples = sample
#         self.transform = transform

#     def __getitem__(self, index):
#         img_path, target, quality_label = self.samples[index]

#         image = Image.open(img_path).convert("RGB")

#         if self.transform is not None:
#             image = self.transform(image)

#         target = np.array(target).astype(np.float32)
#         quality_label = np.array(quality_label).astype(np.int64)

#         return image, target, quality_label

#     def __len__(self):
#         return len(self.samples)

class KONIQ_V2_DATASET(data.Dataset):
    def __init__(self, root, index, patch_num, transform=None):
        super(KONIQ_V2_DATASET, self).__init__()

        self.data_path = root
        imgname = []
        mos_all = []
        quality_all = []

        csv_file = os.path.join(root, "koniq10k_scores_with_quality_label_5bins.csv")

        with open(csv_file) as f:
            reader = csv.DictReader(f)
            for row in reader:
                imgname.append(row["image_name"])

                mos = float(row["MOS_zscore"])
                mos_all.append(mos)

                quality_label = int(row["quality_label"])
                quality_all.append(quality_label)

        # ==============================
        # 关键修改：把 MOS_zscore 归一化到 [0, 1]
        # ==============================
        mos_all = np.array(mos_all, dtype=np.float32)
        score_min = mos_all.min()
        score_max = mos_all.max()
        mos_all = (mos_all - score_min) / (score_max - score_min + 1e-8)

        sample = []
        for _, item in enumerate(index):
            for _ in range(patch_num):
                sample.append(
                    (
                        os.path.join(root, "1024x768", imgname[item]),
                        mos_all[item],
                        quality_all[item]
                    )
                )

        self.samples = sample
        self.transform = transform

    def __getitem__(self, index):
        img_path, target, quality_label = self.samples[index]

        image = Image.open(img_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        target = np.array(target).astype(np.float32)
        quality_label = np.array(quality_label).astype(np.int64)

        return image, target, quality_label

    def __len__(self):
        return len(self.samples)

class SPAQ_V2_DATASET(data.Dataset):
    def __init__(self, root, index, patch_num, transform=None):
        super(SPAQ_V2_DATASET, self).__init__()

        self.data_path = root
        self.transform = transform

        anno_folder = os.path.join(self.data_path, "Annotations")
        xlsx_file = os.path.join(
            anno_folder,
            "Mos and Image attribute scores_quality_5bins.xlsx"
        )

        read = pd.read_excel(xlsx_file)

        imgname = read["Image name"].values.tolist()
        mos_all = read["MOS"].values.astype(np.float32)
        quality_all = read["quality_label"].values.astype(np.int64)

        # MOS 归一化到 [0, 1]
        score_min = mos_all.min()
        score_max = mos_all.max()
        mos_all = (mos_all - score_min) / (score_max - score_min + 1e-8)
        mos_all = mos_all.astype(np.float32)

        sample = []

        for _, item in enumerate(index):
            for _ in range(patch_num):
                sample.append(
                    (
                        os.path.join(
                            self.data_path,
                            "512x384",
                            imgname[item],
                        ),
                        mos_all[item],
                        quality_all[item],
                    )
                )

        self.samples = sample

    def _load_image(self, path):
        try:
            im = Image.open(path).convert("RGB")
        except:
            print("ERROR IMG LOADED:", path)
            random_img = np.random.rand(224, 224, 3) * 255
            im = Image.fromarray(np.uint8(random_img)).convert("RGB")
        return im

    def __getitem__(self, index):
        img_path, target, quality_label = self.samples[index]

        image = self._load_image(img_path)

        if self.transform is not None:
            image = self.transform(image)

        target = np.array(target).astype(np.float32)
        quality_label = np.array(quality_label).astype(np.int64)

        return image, target, quality_label

    def __len__(self):
        return len(self.samples)