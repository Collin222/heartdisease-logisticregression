# data from https://www.kaggle.com/datasets/dileep070/heart-disease-prediction-using-logistic-regression?resource=download
import csv
import math

feature_vectors = []
y = []

ALPHA = 0.01
EPOCHS = 15000

with open("framingham.csv", 'r') as file:
    csvreader = csv.reader(file)
    headers = next(csvreader)
    for row in csvreader:
        features = row[:15]
        features.pop(2)

        invalid_data = False
        for i in range(len(features)):
            s = features[i]
            if s == "NA":
                invalid_data = True
            else:
                if s.find('.') > -1:
                    features[i] = float(features[i])
                else:
                    features[i] = int(features[i])
        if invalid_data:
            continue

        feature_vectors.append(features)
        y.append(int(row[15]))

# number of examples
N = len(feature_vectors)
features = len(feature_vectors[i])

x_test = feature_vectors[(N-740):]
y_test = y[(N-740):]

feature_vectors = feature_vectors[:(N-740)]
y = y[:(N-740)]

print(f"Parsed {N} examples, {len(feature_vectors)} to train, {len(x_test)} to test with {features} features")
N = len(feature_vectors)

def get_all_of_feature(idx):
    data = []
    for i in range(N):
        data.append(feature_vectors[i][idx])
    return data

# normalize features to [0, 1]
features_to_normalize = [1, 3, 8, 9, 10, 11, 12, 13]
for idx in features_to_normalize:
    data = get_all_of_feature(idx)
    mi, ma = min(data), max(data)
    for i in range(N):
        x = feature_vectors[i][idx]
        x_new = (x - mi) / (ma - mi)
        feature_vectors[i][idx] = x_new

print("Done normalizing features")

def dot_product(a, b):
    if len(a) != len(b):
        raise 'unequal dimensions'

    sum = 0
    for i in range(len(a)):
        sum += a[i] * b[i]

    return sum

def add_vectors(a, b):
    if len(a) != len(b):
        raise 'unequal dimensions'
    
    x = []
    for i in range(len(a)):
        x.append(a[i] + b[i])

    return x

def scale_vector(v, a):
    for i in range(len(v)):
        v[i] *= a

def get_scaled_vector(v, a):
    x = []
    for i in range(len(v)):
        x.append(v[i] * a)
    return x

def multiply_vectors(a, b):
    if len(a) != len(b):
        raise 'unequal dimensions'
    
    x = []
    for i in range(len(a)):
        x.append(a[i] * b[i])

    return x

def subtract_vectors(a, b):
    if len(a) != len(b):
        raise 'unequal dimensions'
    
    x = []
    for i in range(len(a)):
        x.append(a[i] - b[i])

    return x

def stringify_vector(v):
    s = '<'
    l = len(v)
    for i in range(l):
        s += str(v[i])
        if i != l - 1:
            s += ', '
    s += '>'
    return s

def sigmoid(z):
    return 1 / (1 + math.exp(-1 * z))

def predict(x, w, b):
    z = dot_product(w, x) + b
    return sigmoid(z)

EPSILON = 1e-9

# shift prediction slightly away from 0 or 1 to follow math rules
def apply_epsilon(a):
    return abs(a - EPSILON)

def compute_dl_dw(w, b, x, y):
    prediction = apply_epsilon(predict(x, w, b))
    dl_df = -1 * ((y / prediction) - ((1 - y) / (1 - prediction)))
    df_dz = prediction * (1 - prediction)
    dz_dw = x
    dl_dw = get_scaled_vector(dz_dw, dl_df * df_dz)
    return dl_dw

def compute_dl_db(w, b, x, y):
    prediction = apply_epsilon(predict(x, w, b))
    dl_df = -1 * ((y / prediction) - ((1 - y) / (1 - prediction)))
    df_dz = prediction * (1 - prediction)
    dz_db = 1
    dl_db = dl_df * df_dz * dz_db
    return dl_db

def calc_avg_loss(w, b):
    sum = 0

    for i in range(N):
        y_real = y[i]
        prediction = apply_epsilon(predict(feature_vectors[i], w, b))
        loss = -1 * (y_real * math.log(prediction) + (1 - y_real) * math.log(1 - prediction))
        sum += loss
    
    avg = sum / float(N)
    return avg

def apply_gradients(w, b):
    sum_dl_dw = [0] * features
    sum_dl_db = 0

    for i in range(N):
        dl_dw = compute_dl_dw(w, b, feature_vectors[i], y[i])
        dl_db = compute_dl_db(w, b, feature_vectors[i], y[i])
        sum_dl_dw = add_vectors(sum_dl_dw, dl_dw)
        sum_dl_db += dl_db

    avg_dl_dw = get_scaled_vector(sum_dl_dw, 1 / float(N) * ALPHA)
    avg_dl_db = sum_dl_db / float(N) * ALPHA

    w = subtract_vectors(w, avg_dl_dw)
    b -= avg_dl_db

    return w, b


def train():
    w = [0] * features
    b = 0

    for e in range(EPOCHS):
        w, b = apply_gradients(w, b)
        
        if e % 400 == 0:
            loss = calc_avg_loss(w, b)
            print(f"epoch: {e} loss: {loss}")
    
    print(f"Done training. weights: {stringify_vector(w)} bias: {b}")

    return w, b

w, b = train()

THRESHOLD = 0.5

def compute_accuracy():
    correct = 0
    
    for i in range(len(x_test)):
        prediction_raw = predict(x_test[i], w, b)
        prediction = 1 if prediction_raw > THRESHOLD else 0
        if prediction == y_test[i]:
            correct += 1
    
    accuracy = round(correct / len(x_test) * 100)
    return accuracy

accuracy = compute_accuracy()
print(f"Accuracy: {accuracy}%")
