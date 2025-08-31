import numpy as np
import random
import time
import matplotlib.pyplot as plt

# FUNCTIONS (activations + loss)
def sigmoid(z):
    return 1 / (1 + np.exp(-z))
def sigmoid_prime(z):
    s = sigmoid(z)
    return s * (1 - s)

def softmax(a):
    exp = np.exp(a - np.max(a))
    return exp / np.sum(exp)

def cross_entropy(pred, true):
    return -np.sum(true * np.log(pred + 1e-9))

# NEURAL NETWORK CLASS
class TwoLayerNN:
    def __init__(self, input_size, hidden_size, output_size):
        
        self.W1 = np.random.randn(hidden_size, input_size) * np.sqrt(1. / input_size)
        self.b1 = np.zeros((hidden_size, 1))
        self.W2 = np.random.randn(output_size, hidden_size) * np.sqrt(1. / hidden_size)
        self.b2 = np.zeros((output_size, 1))

    def forward(self, x):
        self.z1 = np.dot(self.W1, x) + self.b1
        self.a1 = sigmoid(self.z1)
        self.z2 = np.dot(self.W2, self.a1) + self.b2
        self.a2 = softmax(self.z2)
        return self.a2

    def backward(self, x, y_true, learning_rate):
        y_pred = self.a2
        # gradients
        dz2 = y_pred - y_true                  
        dW2 = np.dot(dz2, self.a1.T)
        db2 = dz2
        da1 = np.dot(self.W2.T, dz2)
        dz1 = da1 * sigmoid_prime(self.z1)
        dW1 = np.dot(dz1, x.T)
        db1 = dz1
        # update parameters
        self.W2 -= learning_rate * dW2
        self.b2 -= learning_rate * db2
        self.W1 -= learning_rate * dW1
        self.b1 -= learning_rate * db1

    def compute_loss(self, y_pred, y_true):
        return cross_entropy(y_pred, y_true)

    def predict(self, x):
        probs = self.forward(x)
        return np.argmax(probs)
# LOAD & PREPARE DATA
with open("/Users/jishnu/Downloads/train.csv","r") as f:
    data = f.readlines()[1:]  
    
random.shuffle(data)
split = int(0.8 * len(data))
train_data = data[:split]
test_data = data[split:]
# TRAINING LOOP
input_size = 784
hidden_size = 64
output_size = 10
learning_rate = 0.1
epochs = 10

net = TwoLayerNN(input_size, hidden_size, output_size)

for epoch in range(epochs):
    epoch_loss, correct = 0.0, 0
    start_time = time.time()

    for row in train_data:
        vals = row.strip().split(',')
        y = int(vals[0])
        x = np.asarray(vals[1:], dtype=np.float32).reshape(784,1)/255.0
        target = np.zeros((output_size,1))
        target[y] = 1.0

        y_pred = net.forward(x)
        epoch_loss += net.compute_loss(y_pred, target)
        net.backward(x, target, learning_rate)

    for row in test_data:
        vals = row.strip().split(',')
        y = int(vals[0])
        x = np.asarray(vals[1:], dtype=np.float32).reshape(784,1)/255.0
        pred = net.predict(x)
        correct += (pred == y)

    loss = epoch_loss / len(train_data)
    accuracy = correct / len(test_data)

    print(f"Epoch {epoch+1}/{epochs}  Loss: {loss:.4f}  Test Accuracy: {accuracy*100:.2f}%  Time: {time.time()-start_time:.2f}s")
# FINAL REPORT & SAMPLE PREDICTIONS
print(f"\nFinal Test Accuracy: {accuracy*100:.2f}%")

print("\nSample predictions:")
for i in range(5):
    row = test_data[i].strip().split(',')
    y_true = int(row[0])
    x = np.asarray(row[1:], dtype=np.float32).reshape(784,1)/255.0
    y_pred = net.predict(x)
    img = x.reshape(28,28)
    plt.imshow(img, cmap='Greys'); plt.title(f"True: {y_true} | Pred: {y_pred}"); plt.show()