import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator


def evaluate_model(model_path, test_dir, img_size=224, batch_size=32):
    """
    Evaluate trained model on test data.
    """
    test_gen = ImageDataGenerator(rescale=1./255).flow_from_directory(
        test_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="binary",
        shuffle=False
    )

    model = load_model(model_path)
    predictions = model.predict(test_gen)
    y_pred = (predictions > 0.5).astype(int)

    print(classification_report(test_gen.classes, y_pred))

    cm = confusion_matrix(test_gen.classes, y_pred)
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.show()


if __name__ == "__main__":
    evaluate_model(
        "wildfire_densenet.h5",
        "data/the_wildfire_dataset_2n_version/test"
    )
