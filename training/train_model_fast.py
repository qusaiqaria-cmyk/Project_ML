# train_model_fast.py
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
import os
import numpy as np

# إنشاء مجلد النموذج إذا لم يكن موجوداً
os.makedirs('model', exist_ok=True)

# Data Augmentation محسن
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,  # تقليل التدوير لتسريع التدريب
    zoom_range=0.15,
    horizontal_flip=True,
    validation_split=0.2
)

# تحميل البيانات
train_generator = train_datagen.flow_from_directory(
    'data/plantvillage',
    target_size=(128, 128),  # تقليل حجم الصور لتسريع التدريب
    batch_size=64,  # زيادة حجم الدفعة
    class_mode='categorical',
    subset='training'
)

validation_generator = train_datagen.flow_from_directory(
    'data/plantvillage',
    target_size=(128, 128),
    batch_size=64,
    class_mode='categorical',
    subset='validation'
)

print("عدد الفئات:", train_generator.num_classes)
print("أسماء الفئات:", list(train_generator.class_indices.keys()))

# نموذج CNN سريع ومحسن
model = models.Sequential([
    # الطبقة الأولى
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(128, 128, 3)),
    layers.BatchNormalization(),  # تسريع التقارب
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),
    
    # الطبقة الثانية
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),
    
    # الطبقة الثالثة
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),
    
    # الطبقة الرابعة
    layers.Conv2D(256, (3, 3), activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),
    
    # طبقات fully connected
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(train_generator.num_classes, activation='softmax')
])

# تجميع النموذج بمعدل تعلم محسن
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# عرض بنية النموذج
model.summary()

# Callbacks محسنة
callbacks = [
    EarlyStopping(
        monitor='val_accuracy',
        patience=4,  # تقليل الصبر لتسريع التوقف
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.2,
        patience=2,
        min_lr=0.00001,
        verbose=1
    ),
    ModelCheckpoint(
        'model/best_model_fast.keras',
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
]

print("بدء التدريب السريع...")

# التدريب مع عدد أقل من epochs
history = model.fit(
    train_generator,
    steps_per_epoch=min(100, len(train_generator)),  # تقليل الخطوات لكل epoch
    epochs=15,  # تقليل عدد الـ epochs
    validation_data=validation_generator,
    validation_steps=min(30, len(validation_generator)),
    callbacks=callbacks,
    verbose=1
)

print("تم الانتهاء من التدريب السريع!")

# تقييم النموذج النهائي
print("تقييم النموذج النهائي على بيانات الاختبار...")
test_loss, test_acc = model.evaluate(validation_generator, verbose=0)
print(f"🎯 الدقة النهائية على بيانات الاختبار: {test_acc:.4f}")

# حفظ النموذج النهائي
model.save('model/final_fast_model.keras')
print("✅ تم حفظ النموذج النهائي!")

# حفظ تاريخ التدريب
import pickle
with open('model/training_history_fast.pkl', 'wb') as f:
    pickle.dump(history.history, f)

print("📊 تم حفظ تاريخ التدريب!")

# رسم بياني سريع للأداء (اختياري)
try:
    import matplotlib.pyplot as plt
    
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['accuracy'], label='Training Accuracy')
    plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
    plt.title('Model Accuracy')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['loss'], label='Training Loss')
    plt.plot(history.history['val_loss'], label='Validation Loss')
    plt.title('Model Loss')
    plt.legend()
    
    plt.savefig('model/training_history.png')
    print("📈 تم حفظ الرسم البياني!")
except:
    print("⚠️ لا يمكن إنشاء الرسم البياني (matplotlib غير مثبت)")

print("🎉 تم الانتهاء من التدريب بنجاح!")