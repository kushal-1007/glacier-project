from PIL import Image
import torchvision.transforms as T
import numpy as np
import os


def load_and_convert(image_path):
    # Load the image
    image = Image.open(image_path).convert('RGB')  # Convert to RGB
    return image

def to_float_array(image):
    arr = np.array(image, dtype = np.float64)
    return arr

def get_channels(arr):
    R = arr[:,:,0]
    G = arr[:,:,1]
    B = arr[:,:,2]
    return R, G, B

def preprocess_for_pixel(img_path):
    img = load_and_convert(img_path)
    arr = to_float_array(img)
    R, G, B = get_channels(arr)
    # total number of pixels (height * width)
    total_pixels = int(arr.shape[0]) * int(arr.shape[1])
    return R, G, B, total_pixels, img

def preprocess_resnet(img_path):
    img = load_and_convert(img_path)
    transform = T.Compose([
        T.Resize((224, 224)),  # Resize to the input size expected by ResNet
        T.ToTensor(),          # Convert to tensor
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])  # Normalize as per ResNet requirements
    ])
    tensor = transform(img)
    tensor = tensor.unsqueeze(0)  # Add batch dimension
    return tensor


# if __name__ == "__main__":
 
#     test_image = "images/gangotri_2020_OCT.jpg"

#     if os.path.exists(test_image):
#         R, G, B, total, img = preprocess_for_pixel(test_image)
#         print(f"Loaded: {test_image}")
#         print(f"  Image size: {img.size[0]} x {img.size[1]} px")
#         print(f"  Total pixels: {total:,}")
#         print(f"  R channel shape: {R.shape}, dtype: {R.dtype}")
#         print(f"  R channel range: {R.min():.0f} - {R.max():.0f}")
#         print(f"  G channel range: {G.min():.0f} - {G.max():.0f}")
#         print(f"  B channel range: {B.min():.0f} - {B.max():.0f}")
#     else:
#         print(f"Test image not found at {test_image}")
#         print("Place glacier images in images/ before running this test.")
