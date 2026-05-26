import os
import numpy as np
import cv2
import tensorflow as tf
from tensorflow.keras import layers, models
import matplotlib.pyplot as plt

# ---------- 1. 加载并预处理数据 ----------
print("正在加载数据...")
train_dir = r"C:\Users\h'h\Desktop\fruits-360\Training"
test_dir  = r"C:\Users\h'h\Desktop\fruits-360\Test"

IMG_SIZE = 100

def load_data(data_dir):
    images = []
    labels = []
    for folder_name in os.listdir(data_dir):
        folder_path = os.path.join(data_dir, folder_name)
        if not os.path.isdir(folder_path):
            continue
        
        # 根据文件夹名称判断水果类别
        if "Apple" in folder_name:
            label = 0  # 苹果
        elif "Banana" in folder_name:
            label = 1  # 香蕉
        elif "Orange" in folder_name:
            label = 2  # 橙子
        else:
            continue  # 跳过其他水果
        
        for img_name in os.listdir(folder_path):
            img_path = os.path.join(folder_path, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            images.append(img)
            labels.append(label)
    return np.array(images), np.array(labels)

X_train, y_train = load_data(train_dir)
X_test, y_test = load_data(test_dir)

X_train = X_train.astype("float32") / 255.0
X_test  = X_test.astype("float32") / 255.0

print(f"训练集样本数: {X_train.shape[0]}, 测试集样本数: {X_test.shape[0]}")

# ---------- 2. 搭建CNN模型 ----------
model = models.Sequential([
    layers.Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Conv2D(128, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(3, activation='softmax')
])

model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])
model.summary()

# ---------- 3. 训练模型 ----------
print("\n开始训练...")
history = model.fit(X_train, y_train, epochs=20, batch_size=32,
                    validation_data=(X_test, y_test))

# ---------- 4. 保存模型 ----------
model.save("fruit_cnn_model.h5")
print("\n模型已保存为 fruit_cnn_model.h5")

# ---------- 5. 画准确率/损失曲线 ----------
plt.figure(figsize=(12,4))
plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='训练准确率')
plt.plot(history.history['val_accuracy'], label='验证准确率')
plt.title('模型准确率曲线')
plt.xlabel('训练轮次'); plt.ylabel('准确率')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='训练损失')
plt.plot(history.history['val_loss'], label='验证损失')
plt.title('模型损失曲线')
plt.xlabel('训练轮次'); plt.ylabel('损失值')
plt.legend()

plt.tight_layout()
plt.savefig("training_curves.png", dpi=150)
print("训练曲线已保存为 training_curves.png")