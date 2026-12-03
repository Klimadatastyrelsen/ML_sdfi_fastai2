#based on
#https://docs.fast.ai/10b_tutorial.albumentations.html
#if we want more cahnnels than 4 we need to do something like described here https://albumentations.ai/docs/examples/example_multi_target/

#mamba install -c conda-forge imgaug
#mamba install -c conda-forge albumentations

import os
import sys
import inspect
#we want acces to the libraries one directory above
currentdir = os.path.dirname(os.path.abspath(inspect.getfile(inspect.currentframe())))
parentdir = os.path.dirname(currentdir)
sys.path.insert(0, parentdir)

import random
import numpy as np
import albumentations
from albumentations import ShiftScaleRotate, RandomShadow
from fastai.vision.core import PILImage, PILMask
from fastai.vision.all import *
import sdfi_dataset
import utils.utils as sdfi_utils
import argparse
from PIL import Image
from fastai.vision.data import imagenet_stats
import train
import infer
import pathlib
import ML_sdfi_fastai2.ImageBlockReplacement as ImageBlockReplacement
import ML_sdfi_fastai2.height_channels as height_channels
import matplotlib.cm as cm
import matplotlib.colors as mcolors


"""
Data augmentation for multi-channel images (optical channels + heights such as DSM/DTM).

Rules every transform in this file follows:
1. The image stays float32 from loading to the model. Nothing is cast to uint8 on the way, so
   heights keep their decimals and their sign. (Until December 2026 every wrapper cast the whole
   image to uint8: heights were truncated to whole metres and negative heights wrapped to ~255.)
2. Geometric transforms (flip, rotate, transpose, crop, resize) are applied to all channels and to the mask.
3. Photometric transforms (noise, brightness, shadow, colour jitter) are applied to the optical
   channels only. Heights are not brightened or shadowed.
4. split_idx=0: training only. split_idx=1: validation and inference only. split_idx=None: always.
5. A transform returns the same types it got: a MultiChannelImage and, if a mask came in, a mask
   of the same kind (PILMask before ToTensor, TensorMask after).

Config keys read by get_transforms():
    transforms                    list of transform names
    augmentation_probability      probability of each random transform (default 0.05)
    channel_dropout_probability   probability of channel_dropout (default 0.05)
    photometric_channels          optional list of channel indices that are optical. Default: every
                                  channel whose datatype is not a height (DSM/DTM).
"""

DEFAULT_AUGMENTATION_PROBABILITY = 0.05


def _to_hwc_float32(img):
    """(channels, h, w) tensor/array -> new contiguous float32 numpy array (h, w, channels), as albumentations wants."""
    as_np = img.detach().cpu().numpy() if isinstance(img, torch.Tensor) else np.asarray(img)
    return np.ascontiguousarray(np.transpose(as_np, (1, 2, 0)), dtype=np.float32)


def _to_image(hwc, original):
    """(h, w, channels) numpy array -> float32 image tensor (channels, h, w) of the same class as `original`."""
    cls = type(original) if isinstance(original, TensorImage) else ImageBlockReplacement.MultiChannelImage
    return cls(torch.from_numpy(np.ascontiguousarray(np.transpose(hwc, (2, 0, 1)), dtype=np.float32)))


def _to_mask(mask_np, original):
    """numpy mask -> the kind of mask that came in (TensorMask after ToTensor, PILMask before)."""
    mask_np = np.ascontiguousarray(mask_np)  # flips and rotations hand over views with negative strides
    if isinstance(original, torch.Tensor):
        return type(original)(torch.from_numpy(mask_np).to(original.dtype))
    return PILMask.create(mask_np)


def _as_image_tensor(img):
    """The image as a float32 tensor (channels, h, w); a MultiChannelImage if it was not a tensor already."""
    if not isinstance(img, torch.Tensor):
        img = ImageBlockReplacement.MultiChannelImage(torch.as_tensor(np.asarray(img)))
    return img if img.dtype == torch.float32 else img.float()


class MultiChannelTransform(ItemTransform):
    """
    Base class: with probability p, transform (image, mask), or (image,) alone at inference.

    The coin is flipped here, before anything is converted or copied, so a transform that does not
    fire costs nothing. That matters: a 10-channel 1000x1000 float32 tile is 40 MB.

    Subclasses implement
        transform_image(img)   img: float32 tensor (channels, h, w) -> tensor of the same class
        transform_mask(mask)   mask: numpy array (h, w) -> numpy array. Default: unchanged.
    and may draw their random parameters in draw(img), which is called once per item before both.
    """
    def __init__(self, p=1.0, split_idx=0, order=None):
        ItemTransform.__init__(self, split_idx=split_idx, order=order)
        self.p = p

    changes_mask = True

    def draw(self, img): pass
    def transform_image(self, img): return img
    def transform_mask(self, mask): return mask

    def encodes(self, x):
        if self.p < 1 and random.random() >= self.p:
            return x
        img = _as_image_tensor(x[0])
        self.draw(img)
        out = [self.transform_image(img)]
        if len(x) > 1:
            mask = x[1]
            out.append(_to_mask(self.transform_mask(np.array(mask)), mask) if self.changes_mask else mask)
        return out


class GeometricAlbumentations(MultiChannelTransform):
    """A geometric albumentations transform (built with p=1) applied to all channels and the mask together."""
    def __init__(self, aug, p=1.0, split_idx=0, order=None):
        super().__init__(p=p, split_idx=split_idx, order=order)
        self.aug = aug

    def encodes(self, x):
        if self.p < 1 and random.random() >= self.p:
            return x
        img = x[0]
        if len(x) == 1:
            return [_to_image(self.aug(image=_to_hwc_float32(img))["image"], img)]
        mask = x[1]
        out = self.aug(image=_to_hwc_float32(img), mask=np.array(mask))
        return [_to_image(out["image"], img), _to_mask(out["mask"], mask)]


class PhotometricTransform(MultiChannelTransform):
    """
    Base class for photometric transforms: only the optical channels are changed.

    Heights (every channel not in photometric_channels) and the mask are left untouched.
    Subclasses implement transform_optical(optical), optical: float32 tensor (n_optical, h, w) with
    0-255 values, and return a tensor of the same shape with 0-255 values.
    """
    def __init__(self, p=1.0, split_idx=0, order=None, photometric_channels=None):
        super().__init__(p=p, split_idx=split_idx, order=order)
        self.photometric_channels = photometric_channels

    def optical_indices(self, img):
        if self.photometric_channels is None:
            return list(range(img.shape[0]))
        return list(self.photometric_channels)

    changes_mask = False

    def transform_optical(self, optical): return optical

    def transform_image(self, img):
        idx = self.optical_indices(img)
        if not idx:
            return img
        out = img.clone()
        out[idx] = self.transform_optical(img[idx]).to(out.dtype)
        return out


class PhotometricAlbumentations(PhotometricTransform):
    """
    A photometric albumentations transform (built with p=1) on the optical channels.

    The optical channels hold 0-255 values, so they are handed to albumentations as uint8, which is
    what its photometric transforms are calibrated for, and put back as float32.
    """
    def __init__(self, aug, p=1.0, split_idx=0, order=None, photometric_channels=None):
        super().__init__(p=p, split_idx=split_idx, order=order, photometric_channels=photometric_channels)
        self.aug = aug

    def transform_optical(self, optical):
        as_uint8 = np.ascontiguousarray(optical.detach().cpu().round().clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy())
        augmented = self.aug(image=as_uint8)["image"]
        return torch.from_numpy(np.ascontiguousarray(np.transpose(augmented, (2, 0, 1)))).float()


def get_photometric_channels(experiment_settings_dict):
    """Indices of the optical channels, or None for "all channels" when the config does not say."""
    if experiment_settings_dict.get("photometric_channels") is not None:
        return list(experiment_settings_dict["photometric_channels"])
    if "datatypes" in experiment_settings_dict and "channels" in experiment_settings_dict:
        return height_channels.non_height_channels(experiment_settings_dict["datatypes"], experiment_settings_dict["channels"])
    return None


def get_transforms(experiment_settings_dict):
    """
    param: experiment_settings_dict: dictionary holding all information about what transforms should be aplied
    return: list of fastai item transforms
    """
    p = experiment_settings_dict.get("augmentation_probability", DEFAULT_AUGMENTATION_PROBABILITY)
    p_dropout = experiment_settings_dict.get("channel_dropout_probability", DEFAULT_AUGMENTATION_PROBABILITY)
    photometric_channels = get_photometric_channels(experiment_settings_dict)

    transforms=[]
    for transform_name in experiment_settings_dict["transforms"]:
        #split_idx=0 == only aply on data in trainingset
        if "GaussNoise" == transform_name:
                transforms.append(SegmentationAlbumentationsTransformGaussNoise(split_idx=0, p=p, photometric_channels=photometric_channels))
        elif "Transpose" == transform_name:
                transforms.append(SegmentationAlbumentationsTransformTRanspose(split_idx=0, p=p))
        elif "RandomBrightness" == transform_name:
                transforms.append(SegmentationAlbumentationsTransformBrightness(split_idx=0, p=p, photometric_channels=photometric_channels))
        elif "RandomShadow" == transform_name:
                transforms.append(SegmentationAlbumentationsTransformSHADOW(split_idx=0, p=p, photometric_channels=photometric_channels))
        elif "ShiftScaleRotate" == transform_name:
                transforms.append(SegmentationAlbumentationsTransformSHIFTSCALEROTATE(split_idx=0, p=p))
        elif "VerticalFlip" == transform_name:
                transforms.append(SegmentationAlbumentationsVerticalFlip(split_idx=0, p=p))
        elif "HorizontalFlip" == transform_name:
                transforms.append(SegmentationAlbumentationsHorizontalFlip(split_idx=0, p=p))
        elif "RandomRotate90" == transform_name:
                transforms.append(SegmentationAlbumentationsRandomRotate90(split_idx=0, p=p))
        elif "channel_dropout" == transform_name:
                #order=100: after all other item transforms, so a dropped channel is exactly 0 before /255 and Normalize
                transforms.append(SegmentationAlbumentationsChannel_dropout(droppable_channels=experiment_settings_dict["droppable_channels"], p=p_dropout, split_idx=0, order=100))
        elif "crop" == transform_name:
                #random crop during training, fixed centre crop during validation/inference in order to get the same input each time
                transforms.append(SegmentationAlbumentationsRandomCrop(size=experiment_settings_dict["crop_size"],split_idx=0,order=0))
                transforms.append(SegmentationAlbumentationsCentreCrop(size=experiment_settings_dict["crop_size"],split_idx=1,order=0))
        elif "channel_coruption" == transform_name:
                transforms.append(SegmentationAlbumentationsChannelCorruption(corruptible_channels=experiment_settings_dict["channel_coruption"], p_rotate=p/2, p_flip=p/2, split_idx=0, order=100))
        elif "colorJitter" == transform_name:
                transforms.append(ColorJitter(split_idx=0, photometric_channels=photometric_channels))
        elif "downsize" == transform_name:
                #split_idx=None --> apply for both training and validation
                transforms.append(SegmentationAlbumentationsResize(split_idx=None,max_size = experiment_settings_dict["max_size"]))
        else:
            raise ValueError("no transform with name: "+str(transform_name))
    return transforms

def check_for_nan_in_tensor(tensor,info="info to show if there are nans"):
    """
    stops program if there are any nan in the tensor.
    shows tensor and any potential extra info sent to the function 
    used to check if the transforms introduce nan in the input
    
    :param tensor: pytorch tensor e.g a multichannel image
    :return
    """
    if torch.isnan(tensor).any():
            print("tensor:"+str(tensor))
            print("info:"+str(info))
            sys.exit("stoped excecution becaus of nan in tensor :"+str(info))    



def check_for_nan_in_numpy_array(array,info="info to show if there are nans"):
    """
    stops program if there are any nan in the tensor.
    shows tensor and any potential extra info sent to the function 
    used to check if the transforms introduce nan in the input
    
    :param array: numpy array e.g a multichannel image
    :return
    """
    if np.isnan(array).any():
            print("array:"+str(array))
            print("info:"+str(info))
            sys.exit("stoped excecution becaus of nan in tensor :"+str(info))


# ---------------------------------------------------------------------
# Channel dropout / corruption (act on single channels, no albumentations image maths)
# ---------------------------------------------------------------------
class SegmentationAlbumentationsChannel_dropout(ItemTransform):
    """With probability p, set one randomly chosen channel out of droppable_channels to 0."""
    def __init__(self,droppable_channels,p=DEFAULT_AUGMENTATION_PROBABILITY,split_idx=0, order=100):
        ItemTransform.__init__(self,split_idx=split_idx, order=order)
        self.droppable_channels = list(droppable_channels)
        self.p = p

    def encodes(self, x):
        if not self.droppable_channels or random.random() >= self.p:
            return x
        img = x[0]
        dropped = img.clone() if isinstance(img, torch.Tensor) else _to_image(_to_hwc_float32(img), img)
        dropped[random.choice(self.droppable_channels)] = 0
        return [dropped] + list(x[1:])


class SegmentationAlbumentationsChannelCorruption(ItemTransform):
    def __init__(self, corruptible_channels, p_rotate=0.1, p_flip=0.1, split_idx=0, order=100):
        """
        corruptible_channels: list of channels that can be corrupted
        p_rotate: probability of applying a random 90-degree rotation to a channel
        p_flip: probability of applying random mirroring (flip) to a channel
        The channels are corrupted independently of each other; the mask is left as it is.
        """
        ItemTransform.__init__(self, split_idx=split_idx, order=order)
        self.corruptible_channels = corruptible_channels
        self.aug = albumentations.Compose([
            albumentations.RandomRotate90(p=p_rotate),   # Random 90, 180, 270 degree rotation
            albumentations.Flip(p=p_flip),               # Random horizontal and vertical flip
        ])

    def encodes(self, x):
        if not self.corruptible_channels:
            return x
        img = x[0]
        image = _to_hwc_float32(img)
        for channel_idx in self.corruptible_channels:
            image[..., channel_idx] = self.aug(image=np.ascontiguousarray(image[..., channel_idx]))["image"]
        return [_to_image(image, img)] + list(x[1:])


# ---------------------------------------------------------------------
# Geometric transforms: all channels + mask
# ---------------------------------------------------------------------
#croppping all trainingdata to a certain size in order to save memory and that way be able to enlarge batchsize. 
#randomly cropping instead of preproicessing to crop size makes it posible to handle rotations better. this way we can also produce many different crops from same trainingdata
#The flips, transpose, 90 degree rotations and crops are plain tensor operations: exact for float data and fast.
class _Crop(MultiChannelTransform):
    """Crop image and mask to size (height, width); subclasses choose where."""
    def __init__(self,size,split_idx, order):
        super().__init__(p=1.0, split_idx=split_idx, order=order)
        self.height, self.width = int(size[0]), int(size[1])
    def corner(self, max_top, max_left): raise NotImplementedError
    def draw(self, img):
        full_height, full_width = img.shape[-2:]
        if self.height > full_height or self.width > full_width:
            raise ValueError(f"crop_size {(self.height, self.width)} is larger than the image {(full_height, full_width)}")
        self.top, self.left = self.corner(full_height - self.height, full_width - self.width)
    def transform_image(self, img): return img[:, self.top:self.top + self.height, self.left:self.left + self.width].clone()
    def transform_mask(self, mask): return mask[self.top:self.top + self.height, self.left:self.left + self.width]

class SegmentationAlbumentationsRandomCrop(_Crop):
    def corner(self, max_top, max_left): return random.randint(0, max_top), random.randint(0, max_left)

#fixed centre crop during validaiton in order to get the same input each time
class SegmentationAlbumentationsCentreCrop(_Crop):
    def corner(self, max_top, max_left): return max_top // 2, max_left // 2

class SegmentationAlbumentationsResize(GeometricAlbumentations):
    def __init__(self,max_size,split_idx):
        super().__init__(albumentations.LongestMaxSize(max_size=max_size,p=1,always_apply=True), p=1.0, split_idx=split_idx, order=-1)

class SegmentationAlbumentationsVerticalFlip(MultiChannelTransform):
    def __init__(self,split_idx,p=DEFAULT_AUGMENTATION_PROBABILITY): super().__init__(p=p, split_idx=split_idx)
    def transform_image(self, img): return img.flip(-2)
    def transform_mask(self, mask): return mask[::-1]

class SegmentationAlbumentationsHorizontalFlip(MultiChannelTransform):
    def __init__(self,split_idx,p=DEFAULT_AUGMENTATION_PROBABILITY): super().__init__(p=p, split_idx=split_idx)
    def transform_image(self, img): return img.flip(-1)
    def transform_mask(self, mask): return mask[:, ::-1]

class SegmentationAlbumentationsRandomRotate90(MultiChannelTransform):
    """Rotate by 0, 90, 180 or 270 degrees (each equally likely, as albumentations.RandomRotate90)."""
    def __init__(self,split_idx,p=DEFAULT_AUGMENTATION_PROBABILITY): super().__init__(p=p, split_idx=split_idx)
    def draw(self, img): self.quarter_turns = random.randint(0, 3)
    def transform_image(self, img): return torch.rot90(img, self.quarter_turns, dims=(-2, -1))
    def transform_mask(self, mask): return np.rot90(mask, self.quarter_turns)

class SegmentationAlbumentationsTransformTRanspose(MultiChannelTransform):
    """Swap rows and columns."""
    def __init__(self,split_idx,p=DEFAULT_AUGMENTATION_PROBABILITY): super().__init__(p=p, split_idx=split_idx)
    def transform_image(self, img): return img.transpose(-2, -1).contiguous()
    def transform_mask(self, mask): return mask.T

class SegmentationAlbumentationsTransformSHIFTSCALEROTATE(GeometricAlbumentations):
    def __init__(self,split_idx,p=DEFAULT_AUGMENTATION_PROBABILITY):
        super().__init__(ShiftScaleRotate(p=1, always_apply=True), p=p, split_idx=split_idx)


# ---------------------------------------------------------------------
# Photometric transforms: optical channels only
# ---------------------------------------------------------------------
class SegmentationAlbumentationsTransformGaussNoise(PhotometricTransform):
    """
    Gaussian noise with the parameters of albumentations.GaussNoise for 0-255 images:
    variance drawn from var_limit, independent noise per pixel and channel, result rounded and clipped to 0-255.
    """
    def __init__(self,split_idx,p=DEFAULT_AUGMENTATION_PROBABILITY,photometric_channels=None,var_limit=(10.0, 50.0)):
        super().__init__(p=p, split_idx=split_idx, photometric_channels=photometric_channels)
        self.var_limit = var_limit
    def transform_optical(self, optical):
        sigma = random.uniform(self.var_limit[0], self.var_limit[1]) ** 0.5
        return (optical + torch.randn(optical.shape) * sigma).round_().clamp_(0, 255)

class SegmentationAlbumentationsTransformBrightness(PhotometricTransform):
    """
    One brightness shift for all optical channels, as albumentations.RandomBrightness(limit=0.2) on
    0-255 images: add U(-limit, limit) * 255 and clip to 0-255.
    """
    def __init__(self,split_idx,p=DEFAULT_AUGMENTATION_PROBABILITY,photometric_channels=None,limit=0.2):
        super().__init__(p=p, split_idx=split_idx, photometric_channels=photometric_channels)
        self.limit = limit
    def transform_optical(self, optical):
        return (optical + random.uniform(-self.limit, self.limit) * 255).round_().clamp_(0, 255)

class SegmentationAlbumentationsTransformSHADOW(PhotometricAlbumentations):
    """
    Shadows on the optical channels.

    Needs our patched albumentations.RandomShadow, which handles multi-channel images: the first 4
    optical channels (RGB-NIR) get one set of shadows and, if there are 8 or more, channels 4-8
    (a second RGB-NIR image taken at another time) get another set.
    """
    def __init__(self,split_idx,p=DEFAULT_AUGMENTATION_PROBABILITY,photometric_channels=None):
        super().__init__(albumentations.RandomShadow(p=1, always_apply=True), p=p, split_idx=split_idx, photometric_channels=photometric_channels)

class ColorJitter(PhotometricAlbumentations):
    """
    A class for gently changing the color : (you can experimetn with the settings here :https://explore.albumentations.ai/transform/ColorJitter (or an alternative here https://kornia.readthedocs.io/en/stable/augmentation.html) )
    Only adjusts the first 3 optical channels (RGB). Applied with probability 0.2.
    """
    def __init__(self,split_idx,photometric_channels=None):
        super().__init__(albumentations.ColorJitter(brightness=[0.8,1.2], contrast=[0.8,1.2], saturation=[0.8,1.2], hue=[-0.2,0.2], p=1, always_apply=True), p=0.2, split_idx=split_idx, photometric_channels=photometric_channels)

    def optical_indices(self, img):
        return super().optical_indices(img)[:3]


def set_seed(dls,x=42): #must have dls, as it has an internal random.Random
    """
    In order to sontroll the randomness ascosiated with batch order and transforms
    https://github.com/fastai/fastai/issues/2832#issuecomment-698716520
    """
    #we want the same image to be selected everytime
    inactivate_dls_randomness= True
    if inactivate_dls_randomness:
        dls.rng.seed(x) #added this line
    #we dont want the same transform to be aplied
    inactivate_more_randomness= False
    if inactivate_more_randomness:
        random.seed(x)
        np.random.seed(x)
        torch.manual_seed(x)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(x)        

def visualize_transforms(experiment_settings_dict,image,save_images):


    if image:
        (means,stds) =  (experiment_settings_dict["means"],experiment_settings_dict["stds"]) #imagenet_stats
        #we only want to visualize RGB
        as_np_raw=np.array(Image.open(image))[:,:,0:3]
        means = means[0:3]
        stds = stds[0:3]
        as_np_divided = as_np_raw/255
        print("after / 255 "+str(as_np_divided))
        as_np_meaned = as_np_divided -means
        print("after as_np -means "+str(as_np_meaned))
        as_np_stded = as_np_meaned /stds
        print("after / stds "+str(as_np_stded))
        #if an image is provided we visualize how the image will look like after the transforms are provided
        #the simplest way to look a a certain image after it has been sent through the pipeline is to create a trainer and send aan image through classification
        infer.ad_values_nececeary_for_dataset_loader_creation(experiment_settings_dict)
        dls = sdfi_dataset.get_dataset(experiment_settings_dict)
        #set_seed(dls) when visualizing a single image we want to aply different transforms every time
        training= train.basic_traininFastai2(experiment_settings_dict,dls)
        #load saved weights
        training.learn.load(str(Path(experiment_settings_dict["model_to_load"]).with_suffix("")))
        print("####################################################################################")
        print("######################NOW PREDICTING ON THE IMAGE###########################")
        print("image:"+str(image))
        
        print("as_np_raw "+str(as_np_raw))
        print("as_np_divided "+str(as_np_divided))
        print("as_np_meaned "+str(as_np_meaned))
        print("as_np_meaned "+str(as_np_meaned))
        dl = training.learn.dls.test_dl([pathlib.Path(image)]) # dl = training.learn.dls.test_dl(all_files) # 
        #Does not work with 4 chanel tensors
        #if show:
        #    dl.show_batch()
        
        #sending with_input=True to get_preds() makes it return the input together with the predictions 
        
        
        preds = training.learn.get_preds(dl=dl,with_input=true)
        
        the_input= preds[0]
        the_prediction =  preds[1][0]
        
        
        #show input
        

        
        #change from index_in_batch,channels ,height,width to height,width,channels
        the_input = the_input.squeeze() #remove batch dimension
        the_input=the_input.permute([1,2,0]) ##change from channels ,height,width to height,width,channels
       
        rgb= the_input[:,:,0:3]
        
        print("after removal of 4th channel"+str(rgb))
        
        #reversing the transforms in order to look at the original image
        im_np = np.array(((rgb*np.array(stds))+np.array(means))*255)
        print("im_np before show "+ str(im_np))
        im_np= np.clip(im_np, 0, 255)
        im_np=np.array(im_np,dtype=np.uint8)

        #print("im_np.max()"+str(im_np.max()))
        #print("im_np.min()"+str(im_np.min()))
        print("showing original image without nir channel")
        Image.fromarray(as_np_raw).show()
        print("showing image after it has beeen sent through the data-pipeline and back to reconstructed data-range ")
        Image.fromarray(im_np).show()
        print("showing difference between original image and data augmentated image")
        Image.fromarray(im_np-as_np_raw).show()




    else:
        dls = sdfi_dataset.get_dataset(experiment_settings_dict)
        set_seed(dls)
        #if no image has been provided we simply show some images from the dataset
        
        #get the image from the first image-label pair in the  dataset (after transforms have been aplied)
        for i in range(10):
            (means,stds) =  (experiment_settings_dict["means"],experiment_settings_dict["stds"]) #imagenet_stats
            print("loading the dataset..")
            
            
            #print(next(iter(dls.train)))
            a_batch = next(iter(dls.train)) # dls.train.one_batch()
            
            a_batch_of_images =  a_batch[0]
            a_batch_of_labels =  a_batch[1]
            for j in range(1):
            
                first_image= np.array(a_batch_of_images[0].cpu())
                first_label= np.array(a_batch_of_labels[0].cpu())

                first_image=first_image.transpose([1,2,0])

                save_rgbnir_lidar_image_to_disk = True
                if save_rgbnir_lidar_image_to_disk:
                    #INSPECTING RGB-Nir-lidar
                    try:
                        rgbnirlidar_np = np.array(((first_image*np.array(stds))+np.array(means))*255)
                        rgbnirlidar_np= np.clip(rgbnirlidar_np, 0, 255)
                        rgbnirlidar_np=np.array(rgbnirlidar_np,dtype=np.uint8)

                        lidar = first_image[:,:,4]
                        lidar = lidar -lidar.min()
                        lidar = lidar/lidar.max()
                        lidar = lidar *255
                        Image.fromarray(lidar).save("normalizedlidar.tif")

                        Image.fromarray(np.array(rgbnirlidar_np,dtype=np.uint8)[:,:,0:4]).save("transformed_image_RGBnir.tif")
                        Image.fromarray(np.array(rgbnirlidar_np,dtype=np.uint8)[:,:,0:3]).save("transformed_image_RGB.tif")
                        Image.fromarray(np.array(rgbnirlidar_np,dtype=np.uint8)[:,:,4]).save("transformed_image_lidar.tif")
                    except:
                        print("failed to visualize extra channels")


                #INSPECTING RGB
                rgb= first_image[:,:,0:3]
                means = means[0:3]
                stds = stds[0:3]

                im_np = np.array(((rgb*np.array(stds))+np.array(means))*255)

                im_np= np.clip(im_np, 0, 255)
                im_np=np.array(im_np,dtype=np.uint8)
                if save_images:
                    Image.fromarray(im_np).save("image_"+str(i)+str(j)+".jpg")
                else:
                    Image.fromarray(im_np).show()






                label_data = np.array(first_label,dtype=np.uint8)
                #input(image_data.max())
                #input(image_data.min())
            



                show_label_image = True

                wait_for_enter = False
                if show_label_image:
                    if save_images:
                        # Define the colormap and norm
                        cmap = cm.get_cmap('tab20', 13)  # 'tab20' colormap with 13 unique colors
                        norm = mcolors.Normalize(vmin=0, vmax=12)

                        # Apply the colormap to the label data
                        colored_image = cmap(norm(label_data))

                        # Remove the alpha channel and convert to 8-bit (0-255) RGB format
                        colored_image_rgb = (colored_image[..., :3] * 255).astype(np.uint8)


                        Image.fromarray(colored_image_rgb).save("label_"+str(i)+str(j)+".jpg")
                        #plt.imshow(label_data,cmap="tab20",vmin=0, vmax=10)
                        #plt.axis('off')  # Turn off the axis
                        # Saving the plot to disk without any additional elemnts to make it easier to compare to the input data
                        #plt.savefig("label_"+str(i)+".jpg",bbox_inches='tight', pad_inches=0, format='jpg')
                    else:
                        plt.imshow(label_data,cmap="tab20",vmin=0, vmax=10)
                        plt.show()


                if wait_for_enter:
                    input("PRES ENTER FOR NEXT IMAGE")
            
        #for i in range(10):
        #    dls.show_batch(rows=2, figsize=(7,5))



if __name__ == "__main__":
    """
    Given one or more config-files that defines a training or prediction,
    visualize how images will be transformed during training 
    
    Ways of calling it below:
    
    #verifying that the /255 mean and std normalisations aplied in a good way by predicting on an image (OBS I have not been able to aply the transforms in a good way during inference) 
    #meant to be used like this 
    #python sdfi_transforms.py --config T:\config_files\transforms_befestelse_orthoimages_iter_7.ini --image "T:\trainingdata\befastelse\orthoimages_iteration_3\images\2022_1km_6215_455_0_0.png"
    
    #if you want to check the transformations you should use a .ini file for a training like this 
    #python sdfi_transforms.py --config T:\config_files\train_befestelse_orthoimages_iter_7.ini
        
    """
    
    usage_example="example usage: \n "+r"python sdfi_transforms.py --config T:\config_files\train_befestelse_orthoimages_iter_9.ini"
    # Initialize parser
    parser = argparse.ArgumentParser(
        epilog=usage_example,
        formatter_class=argparse.RawDescriptionHelpFormatter)


    parser.add_argument("-c", "--config", help="one or more paths to experiment config file",nargs ='+',required=True)
    parser.add_argument("-i", "--image", help="one image to send through datapipeline (inclusive transforms)",required=False)
    parser.add_argument('--save_images', action='store_true', default=False)

    args = parser.parse_args()


    for config_file_path in args.config:
        (experiment_settings_dict)= sdfi_utils.load_settings_from_config_file(config_file_path)
        visualize_transforms(experiment_settings_dict,image=args.image,save_images=args.save_images)
