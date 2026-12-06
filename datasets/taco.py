import os
import json
from PIL import Image
import cv2
import torch.nn.functional as F

import numpy as np
import torch 
from torch.utils.data import Dataset
from tqdm import tqdm
import sys
import json 
import random
import torchvision.transforms as transforms
import torchvision.transforms.functional as TF

class TACO(Dataset):

    def __init__(self, 
                args,
                split='val',
                root='/data/carla_dataset/data_collection',
                Max_N=20):
        root = args.root

        self.split = split
        self.model_name = args.model_name
        self.seq_len = args.seq_len
        self.maps = []
        self.id = []
        self.variants = []
        self.scenario_name = []
        self.args =args

        self.videos_list = []
        self.seg_list = []
        self.obj_seg_list = []

        self.idx = []
        self.gt_ego = []
        self.gt_actor = []
        self.slot_eval_gt = []


        self.step = []
        self.start_idx = []
        self.num_class = 64
        self.max_num_obj = []
        
        self.Max_N = Max_N


        max_num_label_a_video = 0
        total_label = 0
        max_frame_a_video = 0
        min_frame_a_video = 100
        total_frame = 0
        total_videos = 0


        n=0

        f = open('../datasets/taco_'+split+'_data.json')
        scenario_list = json.load(f)
        f_label = open('../datasets/taco_'+split+'_label.json')
        label_list = json.load(f_label)
        for scenario in tqdm(scenario_list):
            if not scenario in label_list:
                continue
            gt = label_list[scenario]
                    

            # ------------get labels-------------
            # get multi-instance multi-class labels for object-aware methods
            if self.args.box:
                proposal_train_label, gt_ego, gt_actor = get_labels(args, gt, num_slots=self.Max_N)
            # get multi-instance multi-class labelsfor non-allocated slot-based methods
            elif 'slot' in args.model_name and not args.allocated_slot:
                proposal_train_label, gt_ego, gt_actor = get_labels(args, gt, num_slots=args.num_slots)
            # get multi-label for allocated slot-based and video-level methods
            else:
                gt_ego, gt_actor = get_labels(args, gt, num_slots=args.num_slots)


            # ------------statistics-------------
            if torch.count_nonzero(gt_actor) > max_num_label_a_video:
                max_num_label_a_video = torch.count_nonzero(gt_actor)
            total_label += torch.count_nonzero(gt_actor)
                             
            video_folder = ['downsampled/', 'downsampled_224/']
            if args.model_name == 'mvit' or args.model_name == 'videoMAE':
                video_folder = video_folder[1]
            else:
                video_folder = video_folder[0]

            parent_folder, basic, variant = scenario.split('/')
            scenario_path = os.path.join(root,parent_folder,basic,'variant_scenario',variant)
            video_folder_path = os.path.join(scenario_path,'rgb',video_folder)
            if os.path.isdir(video_folder_path):
                img_files = sorted(f for f in os.listdir(video_folder_path) if f.endswith('.jpg'))
                img_set = set(img_files)
                check_data = [os.path.join(video_folder_path, img) for img in img_files]
            else:
                continue

            if len(check_data) < 50:
                continue

            bg_dir = os.path.join(scenario_path, 'mask', 'background')
            bg_set = set(os.listdir(bg_dir)) if (getattr(args, 'bg_mask', False) and os.path.isdir(bg_dir)) else set()
            obj_dir = os.path.join(scenario_path, 'mask', 'object')
            need_obj = getattr(args, 'obj_mask', False) or (getattr(args, 'plot', False) and getattr(args, 'plot_mode', '') == '')
            obj_set = set(os.listdir(obj_dir)) if (need_obj and os.path.isdir(obj_dir)) else set()

            videos = []
            segs = []
            obj_f = []
            idx = []

            start_frame = int(img_files[0].split('.')[0])
            end_frame = int(img_files[-1].split('.')[0])
            num_frame = end_frame - start_frame + 1
            step = num_frame // self.seq_len

            max_num = 50
            for m in range(max_num):
                start = start_frame + m
                if start_frame + (self.seq_len-1)*step > end_frame:
                    break
                videos_temp = []
                seg_temp = []
                idx_temp = []
                obj_temp = []
                for i in range(start, end_frame+1, step):
                    stem = f"{i:08d}"
                    imgname = f"{stem}.jpg"
                    if imgname in img_set:
                        videos_temp.append(os.path.join(video_folder_path, imgname))
                        idx_temp.append(i - start_frame)
                    if bg_set:
                        segname = f"{stem}.png"
                        if segname in bg_set:
                            seg_temp.append(os.path.join(bg_dir, segname))
                    if obj_set:
                        objname = f"{stem}.npy"
                        if objname in obj_set:
                            obj_temp.append(os.path.join(obj_dir, objname))
                    if len(videos_temp) == self.seq_len:
                        break
                if len(videos_temp) == self.seq_len:
                    videos.append(videos_temp)
                    idx.append(idx_temp)
                    segs.append(seg_temp)
                    obj_f.append(obj_temp)

            self.maps.append(parent_folder)
            self.id.append(basic)
            self.variants.append(variant)
            self.scenario_name.append(os.path.join(parent_folder, basic, variant))
            self.videos_list.append(videos)
            self.idx.append(idx)
            self.seg_list.append(segs)
            self.obj_seg_list.append(obj_f)
            self.gt_ego.append(gt_ego)
            
            if ('slot' in args.model_name and not args.allocated_slot) or args.box:
                self.gt_actor.append(proposal_train_label)
                self.slot_eval_gt.append(gt_actor)
            else:
                self.gt_actor.append(gt_actor)

        if args.box:
            if args.gt:
                self.parse_tracklets() 
            else:
                self.parse_tracklets_detection()

        print('num_videos: ' + str(len(self.variants)))


    def parse_tracklets_detection(self):
        """
            read {scenario}/tracking_pred_2/tracks/front.txt
            format: frame, id, x, y, w, h
        """
        
        def parse_tracklet():
            # frame_id: {id: [x,y,w,h]}
            out = {}
            for line in tracklet:
                line = line.split(' ')[:6]
                frame = int(line[0])
                obj_id = int(line[1])
                box = [int(line[2]),int(line[3]),int(line[2])+int(line[4]),int(line[3])+int(line[5])]
                if frame not in out:
                    out[frame] = {}
                out[frame][obj_id] = box
            return out
            
        
        for data,idx in tqdm(zip(self.videos_list,self.idx)):
            root = data[0][0].split('/')
            root = root[:-3]
            root = '/'+os.path.join(*root)
            f = open(os.path.join(root,'tracks','pred','downsampled.txt'))
            tracklet = f.readlines()
            # parse_tracklet
            tracklet = parse_tracklet()
            f.close()
            # for every sample]
            assert len(data) == len(idx)
            for i,idx_list in enumerate(idx):
                out = np.zeros((self.seq_len,self.Max_N,4))
                obj_id_dict = {}
                # tracklet id
                count = 0
                # img frame id
                for j,index in enumerate(idx_list):
                    try:
                        for obj_id in tracklet[int(index)+1]:
                            if obj_id not in obj_id_dict:
                                obj_id_dict[obj_id] = count
                                count += 1
                            try:
                                out[j][obj_id_dict[obj_id]] = tracklet[int(index)+1][obj_id]
                            except:
                                continue
                    except:
                        continue
                np.save(os.path.join(root,'tracks','pred','%s' % (i)),out)
                        
    def tracklet_counter(self):
        """
            tracklet (List[List[Dict]]):
                T , boxes per_frame , key: obj_id
            return:
                T x N x 4
        """

        for idx, data in enumerate(self.videos_list):
            num_samples = len(data)
            root = data[num_samples//2][0].split('/')
            root = root[:-3]
            root = '/'+os.path.join(*root)
            if not os.path.isdir(os.path.join(root,'tracks')):
                os.mkdir(os.path.join(root,'tracks'))
            if not os.path.isdir(os.path.join(root,'tracks','gt')):
                os.mkdir(os.path.join(root,'tracks','gt'))
            if not os.path.isdir(os.path.join(root,'tracks','pred')):
                os.mkdir(os.path.join(root,'tracks','pred'))
            # read bbox.json
            f = open(os.path.join(root,'bbox.json'))
            bboxs = json.load(f)
            f.close()
            obj_id_dict = {}
            count = 0
            remove_data_list = []
            sample = data[num_samples//2]
            for j,frame_idx in enumerate(sample):
                frame_idx = frame_idx.split('/')[-1][:-4]
                for obj_id, box in bboxs[frame_idx].items():
                    if obj_id not in obj_id_dict:
                        obj_id_dict[obj_id] = count
                        count += 1

                if self.args.num_objects == 10 and count > 10:
                    remove_data_list.append(data)
                    break
                if self.args.num_objects == 20 and count < 10 and count > 20:
                    # self.videos_list.remove(data)
                    # del self.videos_list[idx]
                    remove_data_list.append(data)
                    break
                if self.args.num_objects == 21 and count < 20:
                    # self.videos_list.remove(data)
                    # del self.videos_list[idx]
                    remove_data_list.append(data)
                    break
        for video in self.videos_list:
            remove = False
            for remove_data in remove_data_list:
                print(video)
                print(remove_data)
                if remove_data == video:
                    remove = True
                    break
            if remove:
                self.videos_list.remove(video)


    def __len__(self):
        """Returns the length of the dataset. """
        return len(self.videos_list)

    def __getitem__(self, index):
        """Returns the item at index idx. """
        data = dict()
        data['videos'] = []
        data['bg_seg'] = []
        data['obj_masks'] = []
        data['raw'] = []
        data['ego'] = self.gt_ego[index]
        data['actor'] = self.gt_actor[index]
        data['id'] = self.id[index]
        data['variants'] = self.variants[index]

        data['map'] = self.maps[index]
        if ('slot' in self.args.model_name and not self.args.allocated_slot) or self.args.box:
            data['slot_eval_gt'] = self.slot_eval_gt[index]

        if self.split == 'train':
            sample_idx = random.randint(0, len(self.videos_list[index]) - 1)
        else:
            clip_pos = getattr(self, '_eval_clip_pos', None)
            n_clips = len(self.videos_list[index])
            if clip_pos is None:
                sample_idx = n_clips // 2
            else:
                sample_idx = min(n_clips - 1, max(0, int(round(clip_pos * (n_clips - 1)))))

        seq_videos = self.videos_list[index][sample_idx]
        if self.args.bg_mask:
            seq_seg = self.seg_list[index][sample_idx]
        if self.args.obj_mask or (self.args.plot and self.args.plot_mode==''):
            obj_masks_list = self.obj_seg_list[index][sample_idx]

        # add tracklets
        if self.args.box:
            track_path = seq_videos[0].split('/')
            track_path = track_path[:-3]
            if self.args.gt:
                track_path = '/' + os.path.join(*track_path,'tracks','gt',str(sample_idx)) + '.npy'
            else:
                track_path = '/' + os.path.join(*track_path,'tracks','pred',str(sample_idx)) + '.npy'
            tracklets = np.load(track_path)
            data['box'] = tracklets

        for i in range(self.seq_len):
            x = Image.open(seq_videos[i]).convert('RGB')
            # x = scale(x, 2, self.args.model_name)
            data['videos'].append(x)
            if self.args.plot:
                data['raw'].append(x)
            if self.split =='train' or self.split == 'val':
                if self.args.bg_mask:
                    if self.args.bg_mask and i %self.args.mask_every_frame == 0:
                        data['bg_seg'].append(Image.open(seq_seg[i]).convert('L'))
                if self.args.obj_mask:
                    if self.args.obj_mask and i %self.args.mask_every_frame == 0 or (self.args.plot and self.args.plot_mode==''):
                        data['obj_masks'].append(get_obj_mask(obj_masks_list[i]))
        if self.args.plot:
            data['raw'] = to_np_no_norm(data['raw'])

        # Apply one shared set of ColorJitter + mild Spatial Crop parameters to
        # the whole clip (and aligned bg_seg) so 16 frames stay consistent.
        if self.split == 'train' and getattr(self.args, 'video_aug', False):
            data['videos'], data['bg_seg'] = apply_consistent_spatial_crop(
                data['videos'], data['bg_seg'], scale_range=(0.88, 1.0)
            )
            data['videos'] = apply_consistent_color_jitter(data['videos'])

        data['videos'] = to_np(data['videos'], self.args.model_name, self.args.backbone)
        if self.split == 'train' and getattr(self.args, 'video_aug', False):
            data['videos'] = apply_consistent_random_erasing(data['videos'], prob=0.25)
        data['bg_seg'] = to_np_no_norm(data['bg_seg'])
        return data


def apply_consistent_spatial_crop(images, bg_segs, scale_range=(0.88, 1.0)):
    """Apply the same mild random crop+resize to all 16 RGB frames and bg_seg masks."""
    if not images:
        return images, bg_segs
    w, h = images[0].size
    scale_f = random.uniform(scale_range[0], scale_range[1])
    if scale_f >= 0.995:
        return images, bg_segs
    ch = max(1, int(round(h * scale_f)))
    cw = max(1, int(round(w * scale_f)))
    top = random.randint(0, max(0, h - ch))
    left = random.randint(0, max(0, w - cw))

    cropped_imgs = [
        TF.resized_crop(img, top, left, ch, cw, size=[h, w], interpolation=TF.InterpolationMode.BILINEAR)
        for img in images
    ]
    cropped_bgs = []
    for seg in bg_segs:
        sw, sh = seg.size
        s_top = int(round(top * sh / h))
        s_left = int(round(left * sw / w))
        s_ch = max(1, int(round(ch * sh / h)))
        s_cw = max(1, int(round(cw * sw / w)))
        cropped_bgs.append(
            TF.resized_crop(seg, s_top, s_left, s_ch, s_cw, size=[sh, sw], interpolation=TF.InterpolationMode.NEAREST)
        )
    return cropped_imgs, cropped_bgs


def apply_consistent_random_erasing(video_tensors, prob=0.25, area_range=(0.02, 0.08)):
    """Zero out one small random rectangle consistently across all 16 frame tensors."""
    if not video_tensors or random.random() > prob:
        return video_tensors
    _, h, w = video_tensors[0].shape
    area = h * w * random.uniform(area_range[0], area_range[1])
    aspect = random.uniform(0.5, 2.0)
    eh = max(1, min(h - 1, int(round((area * aspect) ** 0.5))))
    ew = max(1, min(w - 1, int(round((area / aspect) ** 0.5))))
    y0 = random.randint(0, max(0, h - eh))
    x0 = random.randint(0, max(0, w - ew))
    out = []
    for t in video_tensors:
        t2 = t.clone()
        t2[:, y0:y0 + eh, x0:x0 + ew] = 0.0
        out.append(t2)
    return out


def apply_consistent_color_jitter(images, brightness=0.4, contrast=0.4,
                                  saturation=0.4, hue=0.1):
    """Apply the same ColorJitter parameters to every frame in a clip.

    Args:
        images: List of PIL images (the 16 frames of one video).
        brightness, contrast, saturation, hue: Jitter magnitudes, matching the
            semantics of ``torchvision.transforms.ColorJitter``.

    Returns:
        A new list of jittered PIL images. The input list is not modified.
    """
    if not images:
        return images

    def _sample(name, value):
        # Mirror torchvision: either a single magnitude (factor sampled from
        # [1 - m, 1 + m]) or an explicit (min, max) tuple.
        if value is None:
            return None
        if isinstance(value, (list, tuple)):
            lo, hi = float(value[0]), float(value[1])
        else:
            value = float(value)
            if value <= 0:
                return None
            if name == 'hue':
                lo, hi = -value, value
            else:
                lo, hi = max(0.0, 1.0 - value), 1.0 + value
        return random.uniform(lo, hi)

    factors = {}
    order = []
    for name, value in (('brightness', brightness),
                        ('contrast', contrast),
                        ('saturation', saturation),
                        ('hue', hue)):
        factor = _sample(name, value)
        if factor is not None:
            factors[name] = factor
            order.append(name)

    if not order:
        return images

    # Mirror torchvision's ColorJitter, which applies the operations in a
    # random order. The sampled factors are shared by all frames.
    random.shuffle(order)

    jittered = []
    for image in images:
        out = image
        for name in order:
            factor = factors[name]
            if name == 'brightness':
                out = TF.adjust_brightness(out, factor)
            elif name == 'contrast':
                out = TF.adjust_contrast(out, factor)
            elif name == 'saturation':
                out = TF.adjust_saturation(out, factor)
            elif name == 'hue':
                out = TF.adjust_hue(out, factor)
        jittered.append(out)
    return jittered


def get_obj_mask(obj_path):
    obj_masks = np.load(obj_path)
    # obj_masks = list(seg_dict.values())
    if obj_masks.shape[0] == 0:
        obj_masks = torch.zeros([64, 32, 96], dtype=torch.int32)
    else:
        obj_masks = torch.from_numpy(np.stack(obj_masks, 0))
    # img = torch.flip(torch.from_numpy(img).type(torch.int).permute(2,0,1),[0])
    obj_masks = obj_masks.type(torch.int)
    pad_num = 64 - obj_masks.shape[0]
    obj_masks = torch.cat((obj_masks, torch.zeros([pad_num, 32, 96], dtype=torch.int32)), dim=0)
    obj_masks = obj_masks.type(torch.float32)

    return obj_masks


def scale(image, scale=2.0, model_name=None):

    if scale == -1.0:
        (width, height) = (224, 224)
    else:
        (width, height) = (int(image.width // scale), int(image.heighft // scale))
    # (width, height) = (int(image.width // scale), int(image.height // scale))
    im_resized = image.resize((width, height), Image.ANTIALIAS)

    return im_resized



def to_np(v, model_name, backbone):
    if backbone != 'inception':
        transform = transforms.Compose([
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.45, 0.45, 0.45], std=[0.225, 0.225, 0.225])])
    else:
        transform = transforms.Compose([
                        transforms.ToTensor(),
                        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])
    for i, _ in enumerate(v):
        v[i] = transform(v[i])
    return v

def to_np_no_norm(v):
    transform = transforms.Compose([
                transforms.ToTensor(),
                ])
    for i, _ in enumerate(v):
        v[i] = transform(v[i])
    return v

def get_labels(args, gt, num_slots=64):   
    num_class = 64
    model_name = args.model_name
    allocated_slot = args.allocated_slot
    agent_label = gt['agents']
    ego_label = gt['ego']

    ego_table = {'e:z1-z1': 0, 'e:z1-z2': 1, 'e:z1-z3':2, 'e:z1-z4': 3}

    actor_table = { 'c:z1-z2': 0, 'c:z1-z3':1, 'c:z1-z4':2,
                    'c:z2-z1': 3, 'c:z2-z3': 4, 'c:z2-z4': 5,
                    'c:z3-z1': 6, 'c:z3-z2': 7, 'c:z3-z4': 8,
                    'c:z4-z1': 9, 'c:z4-z2': 10, 'c:z4-z3': 11,

                    'c+:z1-z2': 12, 'c+:z1-z3':13, 'c+:z1-z4':14,
                    'c+:z2-z1': 15, 'c+:z2-z3': 16, 'c+:z2-z4': 17,
                    'c+:z3-z1': 18, 'c+:z3-z2': 19, 'c+:z3-z4': 20,
                    'c+:z4-z1': 21, 'c+:z4-z2': 22, 'c+:z4-z3': 23,

                    'b:z1-z2': 24, 'b:z1-z3':25, 'b:z1-z4':26,
                    'b:z2-z1': 27, 'b:z2-z3': 28, 'b:z2-z4': 29,
                    'b:z3-z1': 30, 'b:z3-z2': 31, 'b:z3-z4': 32,
                    'b:z4-z1': 33, 'b:z4-z2': 34, 'b:z4-z3': 35,

                    'b+:z1-z2': 36, 'b+:z1-z3':37, 'b+:z1-z4':38,
                    'b+:z2-z1': 39, 'b+:z2-z3': 40, 'b+:z2-z4': 41,
                    'b+:z3-z1': 42, 'b+:z3-z2': 43, 'b+:z3-z4': 44,
                    'b+:z4-z1': 45, 'b+:z4-z2': 46, 'b+:z4-z3': 47,


                    'p:c1-c2': 48, 'p:c1-c4': 49, 
                    'p:c2-c1': 50, 'p:c2-c3': 51, 
                    'p:c3-c2': 52, 'p:c3-c4': 53, 
                    'p:c4-c1': 54, 'p:c4-c3': 55,

                    'p+:c1-c2': 56, 'p+:c1-c4': 57, 
                    'p+:c2-c1': 58, 'p+:c2-c3': 59, 
                    'p+:c3-c2': 60, 'p+:c3-c4': 61, 
                    'p+:c4-c1': 62, 'p+:c4-c3': 63 
                    }

    ego_label = torch.tensor(ego_label)
    agent_label = torch.FloatTensor(agent_label)
    proposal_train_label = []
    if ('slot' in model_name and not allocated_slot) or 'ARG'in model_name or 'ORN'in model_name:
        proposal_train_label = matches = [x for x in agent_label if x > 0]
        while (len(proposal_train_label)!= num_slots):
            proposal_train_label.append(num_class)
        proposal_train_label = torch.LongTensor(proposal_train_label)
        return proposal_train_label, ego_label, agent_label
    else:
        return ego_label, agent_label