def test_model(model, X_test, y_test):
    loss, acc = model.evaluate(X_test, y_test)
    print("Accuracy:", acc)
    print("Loss:", loss)