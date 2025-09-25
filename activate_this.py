import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from ultralytics import YOLO
import supervision as sv
from sklearn.model_selection import train_test_split
import os
import random

print(f"TensorFlow version: {tf.__version__}")
print(f"Keras version: {keras.__version__}")


class HybridPlantDetector:
    def __init__(self, img_size=224):
        self.img_size = img_size
        self.yolo_model = None
        self.classifier_model = None
        self.class_names = []

        self.class_colors = {
            'healthy': (0, 255, 0),  # зелёный для здоровых растений
            'weed_type1': (0, 165, 255),  # оранжевый для сорняков
            'disease_type1': (0, 0, 255)  # красный для болячек
        }

    # !!!YOLO ДЕТЕКЦИЯ!!!
    def setup_yolo_detector(self, yolo_model_path='yolo11m.pt'):
        """Инициализация YOLO детектора"""
        try:
            self.yolo_model = YOLO(yolo_model_path)
            print("YOLO детектор инициализирован")
        except Exception as e:
            print(f"Ошибка загрузки YOLO: {e}")
            print("YOLO автоматически скачает модель при первом использовании")

    def detect_objects(self, image_path, conf_threshold=0.3):
        """Детекция объектов с помощью YOLO"""
        if self.yolo_model is None:
            self.setup_yolo_detector()

        # загружаем изображения
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Не удалось загрузить изображение: {image_path}")

        # !детекция YOLO!
        results = self.yolo_model.predict(
            source=image,
            conf=conf_threshold,
            imgsz=640,
            verbose=False
        )

        detections = sv.Detections.from_ultralytics(results[0])

        return detections, image

    def extract_detected_regions(self, image, detections):
        """Извлечение регионов с обнаруженными объектами"""
        cropped_images = []
        bboxes = []

        for i, (x1, y1, x2, y2) in enumerate(detections.xyxy):
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

            # вырезаем регион
            crop = image[y1:y2, x1:x2]
            if crop.size > 0:  # проверка того, что регион не пустой
                cropped_images.append(crop)
                bboxes.append((x1, y1, x2, y2))

        return cropped_images, bboxes

    def visualize_detections(self, image, detections, cropped_images):
        """Визуализация детекций и вырезанных регионов"""
        # Аннотация исходного изображения
        box_annotator = sv.BoxAnnotator(thickness=2, text_scale=0.5)
        labels = [f"Object {i + 1}" for i in range(len(detections))]
        annotated_image = box_annotator.annotate(
            scene=image.copy(),
            detections=detections,
            labels=labels
        )

        # визуализация
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))

        # исходное изображение с детекциями
        axes[0].imshow(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB))
        axes[0].set_title('YOLO Detections')
        axes[0].axis('off')

        # вырезанные регионы
        if cropped_images:
            # первые 4 региона
            for i, crop in enumerate(cropped_images[:4]):
                row = i // 2
                col = i % 2
                if row < 2 and col < 2:
                    axes[1].imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    axes[1].set_title(f'Region {i + 1}')
                    axes[1].axis('off')

        plt.tight_layout()
        plt.show()

    # !!!KERAS/TENSORFLOW КЛАССИФИКАЦИЯ!!!
    def create_classification_dataset(self, data_dir):
        """Создание датасета для классификатора - БЕЗ one-hot"""
        data_dir = Path(data_dir)
        images = []
        labels = []

        # автоматически определяются классы
        self.class_names = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
        print(f"Classes found: {self.class_names}")

        for class_idx, class_name in enumerate(self.class_names):
            class_dir = data_dir / class_name
            if class_dir.exists():
                for img_file in class_dir.glob('*.*'):
                    if img_file.suffix.lower() in ['.jpg', '.jpeg', '.png']:
                        images.append(str(img_file))
                        labels.append(class_idx)  # !целочисленные метки!

        print(f"Total images for classification: {len(images)}")
        return images, labels

    def load_and_preprocess_image(self, image_path, label):
        """Загрузка и предобработка изображения для классификатора - SPARSE версия"""
        image = tf.io.read_file(image_path)
        image = tf.image.decode_jpeg(image, channels=3)
        image = tf.image.resize(image, [self.img_size, self.img_size])
        image = tf.cast(image, tf.float32) / 255.0
        return image, label  # !метка остаётся числом!

    def build_classifier_model(self, num_classes):
        """Построение модели классификатора на Keras"""
        inputs = keras.Input(shape=(self.img_size, self.img_size, 3))

        # аугментация данных (техника искусственного расширения обучающего набора данных путём создания модифицированных версий имеющихся примеров)
        x = layers.RandomRotation(0.1)(inputs)
        x = layers.RandomZoom(0.1)(x)
        x = layers.RandomFlip("horizontal")(x)

        # архитектура свёрточной нейронки
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.5)(x)

        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.5)(x)

        x = layers.Conv2D(128, (3, 3), activation='relu', padding='same')(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D((2, 2))(x)
        x = layers.Dropout(0.5)(x)

        x = layers.Flatten()(x)
        x = layers.Dense(256, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.6)(x)

        # выходной слой
        outputs = layers.Dense(num_classes, activation='softmax')(x)

        model = keras.Model(inputs=inputs, outputs=outputs)
        return model

    def train_classifier(self, data_dir, epochs=30, batch_size=32):
        """Обучение классификатора - ИСПРАВЛЕННАЯ ВЕРСИЯ"""
        images, labels = self.create_classification_dataset(data_dir)

        # проверяем минимальное количество изображений
        if len(images) < 6:
            print("Слишком мало изображений для обучения! Нужно минимум 6.")
            return None

        # разделяем на тренировачную (обучение) и валидационную (проверка качества) выборки
        X_train, X_val, y_train, y_val = train_test_split(
            images, labels, test_size=0.2, random_state=42, stratify=labels
        )

        # создание tf.data.Dataset
        train_dataset = tf.data.Dataset.from_tensor_slices((X_train, y_train))
        train_dataset = train_dataset.map(self.load_and_preprocess_image,
                                          num_parallel_calls=tf.data.AUTOTUNE)
        train_dataset = train_dataset.shuffle(1000).batch(batch_size).prefetch(tf.data.AUTOTUNE)

        val_dataset = tf.data.Dataset.from_tensor_slices((X_val, y_val))
        val_dataset = val_dataset.map(self.load_and_preprocess_image,
                                      num_parallel_calls=tf.data.AUTOTUNE)
        val_dataset = val_dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)

        # построение и компиляция модели
        self.classifier_model = self.build_classifier_model(len(self.class_names))

        # компиляция с SPARSE categorical crossentropy (функция потерь для разреженных категориальных переменных)
        self.classifier_model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.0001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        # Callbacks
        callbacks = [
            keras.callbacks.ModelCheckpoint(
                'best_classifier.keras',
                save_best_only=True,
                monitor='val_loss'
            ),
            keras.callbacks.EarlyStopping(
                patience=10,
                restore_best_weights=True
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                verbose=1
            )
        ]

        # обучение :D
        print("Training classifier...")
        history = self.classifier_model.fit(
            train_dataset,
            epochs=epochs,
            validation_data=val_dataset,
            callbacks=callbacks,
            verbose=1
        )

        return history

    def classify_region(self, image_region):
        """Классификация вырезанного региона"""
        if self.classifier_model is None:
            # Попробуем загрузить сохраненную модель
            try:
                self.classifier_model = keras.models.load_model('best_classifier.keras')
                print("Загружена сохраненная модель классификатора")
            except:
                raise ValueError("Classifier not trained. Train first or load pre-trained model.")

        # предобработка региона
        if len(image_region.shape) == 3:
            image_region = cv2.resize(image_region, (self.img_size, self.img_size))
            image_region = image_region.astype('float32') / 255.0
            image_region = np.expand_dims(image_region, axis=0)

            # предсказание
            predictions = self.classifier_model.predict(image_region, verbose=0)
            predicted_class_idx = np.argmax(predictions[0])
            confidence = predictions[0][predicted_class_idx]

            return {
                'class': self.class_names[predicted_class_idx],
                'confidence': float(confidence),
                'all_predictions': predictions[0].tolist()
            }

        return None

    # !!!ГИБРИДНЫЙ ПАЙПЛАЙН С РИСОВАНИЕМ РАМОК!!!
    def full_detection_pipeline(self, image_path, conf_threshold=0.3):
        """Полный пайплайн: YOLO детекция + Keras классификация + Рисование рамок"""
        # детекция объектов YOLO
        print("Step 1: YOLO Object Detection...")
        detections, original_image = self.detect_objects(image_path, conf_threshold)

        if len(detections) == 0:
            print("No objects detected!")
            output_path = image_path.replace('.jpg', '_detected.jpg')
            cv2.imwrite(output_path, original_image)
            print(f"Original image saved: {output_path}")
            return []

        # извлечение регионов
        print("Step 2: Extracting regions...")
        cropped_regions, bboxes = self.extract_detected_regions(original_image, detections)

        # классификация каждого региона
        print("Step 3: Keras/TensorFlow Classification...")
        results = []

        for i, region in enumerate(cropped_regions):
            classification_result = self.classify_region(region)
            if classification_result:
                results.append({
                    'region_id': i,
                    'bbox': bboxes[i],
                    'classification': classification_result
                })
                print(f"Region {i + 1}: {classification_result['class']} "
                      f"(confidence: {classification_result['confidence']:.2%})")

        # рисование цветных рамок и подписей
        print("Step 4: Drawing bounding boxes...")
        final_image = self.draw_detection_results(original_image, results)

        # сохранение и отображение результата
        output_path = image_path.replace('.jpg', '_detected.jpg')
        cv2.imwrite(output_path, final_image)
        print(f"Result saved: {output_path}")

        # результат
        self.show_detection_result(final_image, results)

        return results

    def draw_detection_results(self, image, results):
        """Рисование цветных рамок и подписей на изображении"""
        annotated_image = image.copy()

        for result in results:
            x1, y1, x2, y2 = result['bbox']
            class_name = result['classification']['class']
            confidence = result['classification']['confidence']

            # получаем цвет для класса
            color = self.class_colors.get(class_name, (255, 255, 255))  # Белый по умолчанию

            # рисуем bounding box
            cv2.rectangle(annotated_image, (x1, y1), (x2, y2), color, 3)

            # рисуем фон для текста
            label = f"{class_name}: {confidence:.2%}"
            (text_width, text_height), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )

            # рисуем прямоугольник под текст
            cv2.rectangle(annotated_image,
                          (x1, y1 - text_height - 10),
                          (x1 + text_width, y1),
                          color, -1)  # -1 means filled rectangle

            # добавляем текст
            cv2.putText(annotated_image, label, (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return annotated_image

    def show_detection_result(self, image, results):
        """Отображение результата с легендой"""
        # создаём фигуру с двумя способами размещения нескольких графиков в одной фигуре
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 8))

        # показываем изображение с детекциями
        ax1.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        ax1.set_title('Детекция сорняков и болезней растений', fontsize=16, fontweight='bold')
        ax1.axis('off')

        # создаём легенду
        legend_text = "ЛЕГЕНДА:\n\n"
        for class_name, color in self.class_colors.items():
            color_rgb = [c / 255 for c in color[::-1]]  # BGR to RGB and normalize
            legend_text += f"■ {class_name}\n"

        legend_text += f"\nОбнаружено объектов: {len(results)}"

        if results:
            legend_text += "\n\nДЕТАЛИ:\n"
            for result in results:
                class_name = result['classification']['class']
                confidence = result['classification']['confidence']
                legend_text += f"• {class_name}: {confidence:.2%}\n"

        ax2.text(0.1, 0.9, legend_text, transform=ax2.transAxes, fontsize=14,
                 verticalalignment='top', bbox=dict(boxstyle="round", facecolor="wheat"))
        ax2.axis('off')
        ax2.set_title('Результаты анализа', fontsize=16, fontweight='bold')

        plt.tight_layout()
        plt.show()

    def plot_training_history(self, history):
        """Визуализация процесса обучения"""
        if history is None:
            print("No training history available")
            return

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

        # Accuracy - показываем долю правильных предсказаний модели относительно общего числа предсказаний
        ax1.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
        ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
        ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Accuracy')
        ax1.legend()
        ax1.grid(True)

        # Loss - функция потерь
        ax2.plot(history.history['loss'], label='Training Loss', linewidth=2)
        ax2.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
        ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Loss')
        ax2.legend()
        ax2.grid(True)

        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()


# !!!ПРИМЕР ИСПОЛЬЗОВАНИЯ!!!
def create_test_field_image():
    """Создает тестовое изображение поля с растениями"""
    # создание зелёного фона (а-ля поле)
    field = np.zeros((600, 800, 3), dtype=np.uint8)
    field[:, :] = (0, 100, 0)  # Зеленый цвет

    # добавляем случайные растения
    for i in range(10):
        x, y = random.randint(50, 750), random.randint(50, 550)
        size = random.randint(30, 60)

        # случайно выбирается тип растения
        plant_type = random.choice(['healthy', 'weed', 'disease'])

        if plant_type == 'healthy':
            color = (0, 255, 0)  # зелёный
        elif plant_type == 'weed':
            color = (0, 165, 255)  # оранжевый
        else:
            color = (0, 0, 255)  # красный

        # рисуем растение (простой круг)
        cv2.circle(field, (x, y), size, color, -1)
        cv2.circle(field, (x, y), size, (255, 255, 255), 2)

    # сохраняем изображение на рабочий стол
    test_path = r"C:\Users\user\Desktop\test_field.png"
    cv2.imwrite(test_path, field)
    print(f"Создано тестовое изображение: {test_path}")
    return test_path


def main():
    detector = HybridPlantDetector(img_size=224)
    # путь
    data_path = r"C:\Users\user\Desktop\plant_dataset"

    # проверка существования пути
    if not Path(data_path).exists():
        print(f"ОШИБКА: Путь {data_path} не существует!")
        print("Создайте папку с такой структурой:")
        print("plant_dataset/")
        print("├── healthy/")
        print("├── weed_type1/")
        print("└── disease_type1/")
        return

    print("=== SETTING UP YOLO ===")
    detector.setup_yolo_detector('yolo11m.pt')

    print("\n=== TRAINING CLASSIFIER ===")
    history = detector.train_classifier(
        data_dir=data_path,
        epochs=30,
        batch_size=8
    )

    if history is not None:
        detector.plot_training_history(history)

        # сохранение модели
        detector.classifier_model.save('plant_classifier.keras')
        print("Classifier saved as 'plant_classifier.keras'")

        # тестирование на примере изображения
        print("\n=== TESTING DETECTION PIPELINE ===")

        # если нет - создаём тестовое изображение
        test_image_path = r"C:\Users\user\Desktop\test_field.png"
        if not os.path.exists(test_image_path):
            test_image_path = create_test_field_image()

        # запускаем полный пайплайн детекции
        results = detector.full_detection_pipeline(test_image_path)

        print("\n=== FINAL RESULTS ===")
        for result in results:
            print(f"Объект {result['region_id'] + 1}:")
            print(f"  Тип: {result['classification']['class']}")
            print(f"  Уверенность: {result['classification']['confidence']:.2%}")
            print(f"  Координаты: {result['bbox']}")
            print()
    else:
        print("Обучение не завершено из-за ошибок")


if __name__ == "__main__":
    main()