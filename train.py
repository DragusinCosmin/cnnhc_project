from cnn_model import create_model

def train_model(X_train, y_train, input_shape, num_classes):
    model = create_model(input_shape, num_classes)

    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )

    model.fit(X_train, y_train, epochs=10, batch_size=32)

    return model