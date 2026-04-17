import torchvision.transforms as T

def get_transforms(train=False):
    transforms = []

    transforms.append(T.ToTensor())

    if train:
        transforms.append(T.RandomHorizontalFlip(0.5))

    return T.Compose(transforms)
