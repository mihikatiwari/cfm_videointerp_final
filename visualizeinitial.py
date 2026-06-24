import matplotlib.pyplot as plt

epochs = list(range(1, 21))
train = [0.0387, 0.0322, 0.0280, 0.0261, 0.0254, 0.0249, 0.0246, 0.0245, 0.0238, 0.0233,
         0.0232, 0.0230, 0.0225, 0.0221, 0.0220, 0.0217, 0.0212, 0.0209, 0.0204, 0.0204]
val   = [0.0344, 0.0293, 0.0266, 0.0253, 0.0251, 0.0247, 0.0238, 0.0235, 0.0231, 0.0230,
         0.0228, 0.0227, 0.0220, 0.0217, 0.0217, 0.0217, 0.0209, 0.0207, 0.0203, 0.0197]

plt.figure(figsize=(6,4))
plt.plot(epochs, train, label="train_loss", marker="o")
plt.plot(epochs, val, label="val_loss", marker="s")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Vimeo90K OT-CFM Training Curve (Job 2808600)")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("loss_curve.png", dpi=200)
plt.show()