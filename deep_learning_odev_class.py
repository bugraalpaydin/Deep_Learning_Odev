# ==============================================================================
# TAM VE DÜZELTİLMİŞ PROJE KODU (GÖRSELLEŞTİRME EKLENDİ)
# ==============================================================================

import os
import shutil
import json
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.utils import image_dataset_from_directory
from tensorflow.data.experimental import cardinality
from tensorflow.keras import layers # Bu import'un doğru olması gerekiyordu, önceki hata çözüldü.


# kaggle api ekleme
KAGGLE_API_TOKEN = "KGAT_937d640800444e0680a119cdffb67630" 

kaggle_json_content = {"username": "bugraaydn", "key": KAGGLE_API_TOKEN}

!mkdir -p ~/.kaggle
with open('/root/.kaggle/kaggle.json', 'w') as f:
    json.dump(kaggle_json_content, f)
!chmod 600 /root/.kaggle/kaggle.json

print("Veri seti kontrol ediliyor...")
# Veri seti zaten varsa tekrar indirme
if not os.path.exists("microorganism-image-classification.zip"):
    print("İndiriliyor...")
    !kaggle datasets download -d mdwaquarazam/microorganism-image-classification
else:
    print("Zip dosyası zaten mevcut, indirme atlandı.")

target_dir = "microorganism_data"
if not os.path.exists(target_dir):
    print(f"Zip dosyası '{target_dir}' klasörüne açılıyor...")
    !unzip -q microorganism-image-classification.zip -d $target_dir
else:
    print(f"Klasör zaten var: {target_dir}, açma işlemi atlandı.")

print("\n--- Dosya Doğrulama ve Temizlik Başlıyor ---")
data_dir = '/content/microorganism_data/Micro_Organism'
valid_extensions = ['jpg', 'jpeg', 'png', 'bmp', 'gif']
deleted_count = 0

# 1. Gizli .ipynb_checkpoints klasörlerini sil


# 2. Her dosyayı TensorFlow ile kontrol et
for root, dirs, files in os.walk(data_dir):
    for filename in files:
        file_path = os.path.join(root, filename)

        # Uzantı kontrolü
        ext = filename.split('.')[-1].lower()
        if ext not in valid_extensions:
            print(f"Siliniyor (Geçersiz Uzantı): {filename}")
            try:
                os.remove(file_path)
                deleted_count += 1
            except: pass
            continue

        # İçerik kontrolü (TensorFlow ile okumayı dene)
        try:
            file_contents = tf.io.read_file(file_path)
            # Resmi decode etmeyi dene, hata verirse bozuktur
            _ = tf.io.decode_image(file_contents, channels=3, expand_animations=False)
        except Exception as e:
            print(f"Siliniyor (TensorFlow Okuyamadı): {filename}")
            try:
                os.remove(file_path)
                deleted_count += 1
            except: pass

print(f"Temizlik Tamamlandı. Toplam {deleted_count} dosya silindi.")

# ------------------------------------------------------------------------------
# 3. VERİ YÜKLEME VE BÖLME
# ------------------------------------------------------------------------------
BATCH_SIZE = 32
IMG_SIZE = (180, 180)

print("\nVeri setleri oluşturuluyor...")
# Eğitim Seti
train_dataset = image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='int'
)

# Doğrulama Seti
validation_dataset = image_dataset_from_directory(
    data_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='int'
)

# Test Seti (Validation'dan ayırarak)
val_batches = cardinality(validation_dataset)
test_dataset = validation_dataset.take(val_batches // 2)
validation_dataset = validation_dataset.skip(val_batches // 2)

class_names = train_dataset.class_names
NUM_CLASSES = len(class_names)
print(f"Sınıflar ({NUM_CLASSES}): {class_names}")

# Performans Optimizasyonu
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
validation_dataset = validation_dataset.cache().prefetch(buffer_size=AUTOTUNE)
test_dataset = test_dataset.cache().prefetch(buffer_size=AUTOTUNE)

# ==============================================================================
# PROJE ADIMI 2: ÖRNEK GÖRSELLEŞTİRME (Hocanızın İstediği Kısım)
# ==============================================================================

print("\n--- Adım 2: Veri Setinden Örnek Görüntüler ---")
plt.figure(figsize=(10, 10))
for images, labels in train_dataset.take(1):
    for i in range(9):
        ax = plt.subplot(3, 3, i + 1)
        # Görüntüleri 0-255 aralığına çevirip göster
        plt.imshow(images[i].numpy().astype("uint8")) 
        plt.title(class_names[labels[i].numpy()])
        plt.axis("off")
plt.show()


# ==============================================================================
# PROJE ADIMI 7, 8 ve 9: DROPOUT + DATA AUGMENTATION + EĞİTİM
# ==============================================================================


# 1. Augmentation Boru Hattını Tanımla
data_augmentation = keras.Sequential([
    layers.RandomFlip("horizontal", name="aug_flip"), 
    layers.RandomRotation(0.1, name="aug_rotate"),       
    layers.RandomZoom(0.1, name="aug_zoom"),          
], name="data_augmentation_pipeline")


def build_model_with_augmentation(num_classes):
    
    inputs = keras.Input(shape=(180, 180, 3), name="input_image")
    
    # --- PROJE ADIMI 9: DATA AUGMENTATION ENTEGRASYONU ---
    x = data_augmentation(inputs) 
    
    # Normalizasyon katmanı (Rescaling)
    x = layers.Rescaling(1./255, name="rescale_layer")(x)
    
    # Evrişim Katmanları (Aynı mimari)
    x = layers.Conv2D(32, 3, activation="relu", name="conv1")(x)
    x = layers.MaxPooling2D(2, name="pool1")(x)
    
    x = layers.Conv2D(64, 3, activation="relu", name="conv2")(x)
    x = layers.MaxPooling2D(2, name="pool2")(x)
    
    x = layers.Conv2D(128, 3, activation="relu", name="conv3")(x)
    x = layers.MaxPooling2D(2, name="pool3")(x)
    
    # Sınıflandırma Başlığı
    x = layers.Flatten(name="flatten")(x)
    
    # --- PROJE ADIMI 7: DROPOUT ENTEGRASYONU ---
    x = layers.Dropout(0.5, name="dropout_layer")(x)
    
    x = layers.Dense(64, activation="relu", name="dense1")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name="Microorganism_Model_Augmented")
    
    model.compile(
        optimizer="rmsprop",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model

# Modeli oluştur ve özetle
model_augmented = build_model_with_augmentation(NUM_CLASSES)
print("--- Adım 9: Data Augmentation Model Özeti ---")
model_augmented.summary() 


# -------------------------------------------------------------------------
# PROJE ADIMI 8: OPTİMAL EPOCH İLE EĞİTİM VE KAYDETME
# -------------------------------------------------------------------------

# 1. EarlyStopping Callback'ini tanımla (Validation Loss durunca durdur)
callbacks = [
    keras.callbacks.ModelCheckpoint(
        filepath='best_model_augmented.keras', # En iyi modeli kaydet (Adım 8)
        monitor='val_loss',
        save_best_only=True, # Sadece en düşük val_loss veren modeli kaydet
        verbose=1
    ),
    keras.callbacks.EarlyStopping(
        monitor='val_loss', 
        patience=10 # 10 epoch boyunca val_loss iyileşmezse durdur
    )
]

print("\n--- Adım 8 & 9: Optimal Eğitim (Augmentation + Kayıt) Başlıyor ---")
history_augmented = model_augmented.fit(
    train_dataset,
    epochs=100, # Max epoch sayısını artırdık, EarlyStopping durduracak
    validation_data=validation_dataset,
    callbacks=callbacks, # Callback'leri fit'e geçiriyoruz
    verbose=1
)

# 2. Modeli Test Verisi Üzerinde Değerlendirme (Adım 8)

# En iyi modeli yükle
best_model = keras.models.load_model('best_model_augmented.keras')

# Test verisi üzerinde performansı gör
test_loss, test_acc = best_model.evaluate(test_dataset)

print(f"\n--- Adım 8: Test Sonuçları ---")
print(f"Test Kaybı (Loss): {test_loss:.4f}")
print(f"Test Doğruluğu (Accuracy): {test_acc:.4f}")


# 3. Grafikleri Çizdir (Final Sonuçlar)
acc = history_augmented.history['accuracy']
val_acc = history_augmented.history['val_accuracy']
loss = history_augmented.history['loss']
val_loss = history_augmented.history['val_loss']
epochs_range = range(1, len(acc) + 1)

plt.figure(figsize=(12, 5))

# 1. ALT GRAFİK: Accuracy
plt.subplot(1, 2, 1) # 1. Satır, 2. Sütun, 1. Grafik
plt.plot(epochs_range, acc, 'bo', label='Training Accuracy')
plt.plot(epochs_range, val_acc, 'b', label='Validation Accuracy')
plt.title('Accuracy (Augmentation + Dropout)')
plt.xlabel('Epochs') 
plt.ylabel('Accuracy')
plt.legend()


# 2. ALT GRAFİK: Loss
plt.subplot(1, 2, 2) # 1. Satır, 2. Sütun, 2. Grafik
plt.plot(epochs_range, loss, 'bo', label='Training Loss')
plt.plot(epochs_range, val_loss, 'b', label='Validation Loss')
plt.title('Loss (Augmentation + Dropout)')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()

plt.tight_layout() 
plt.show()
