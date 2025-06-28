import matplotlib.pyplot as plt
import torchvision

def gorselleri_goster_ve_tahmin_et(model, dataloader, class_names, device, num_images=6):
    model.eval()
    images_so_far = 0
    fig = plt.figure(figsize=(12, 8))

    with torch.no_grad():
        for inputs, labels in dataloader:
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)

            for j in range(inputs.size()[0]):
                images_so_far += 1
                ax = plt.subplot(num_images // 3, 3, images_so_far)
                ax.axis('off')
                ax.set_title(f'Tahmin: {class_names[preds[j]]}')
                img = inputs.cpu().data[j]
                img = img * torch.tensor([0.229, 0.224, 0.225]).view(3,1,1) + torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
                img = img.clamp(0, 1)
                plt.imshow(img.permute(1, 2, 0).numpy())

                if images_so_far == num_images:
                    plt.show()
                    return