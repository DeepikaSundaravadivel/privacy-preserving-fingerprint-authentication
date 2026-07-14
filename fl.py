import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics.pairwise import cosine_similarity
from PIL import Image
from glob import glob
from model import preprocess_image, load_users, build_model, create_projection, generate_ct

IMG_SIZE = (128, 128)
EMBED_DIM = 128
PROJECTION_DIM = 64
DATASET_PATH = "data/FVC2002/DB1"
NUM_CLIENTS = 3
DP_NOISE = 0.05   # set 0 to disable DP

def load_users(dataset_path):
    users = {}
    images = glob(os.path.join(dataset_path, "*.tif"))

    for img in images:
        name = os.path.basename(img)
        user_id = name.split("_")[0]

        if user_id not in users:
            users[user_id] = []

        users[user_id].append(img)

    return users

def split_data(users, num_clients=NUM_CLIENTS):
    user_ids = list(users.keys())
    np.random.shuffle(user_ids)
    splits = np.array_split(user_ids, num_clients)

    client_data = []
    for split in splits:
        data = {uid: users[uid] for uid in split}
        client_data.append(data)

    return client_data

def train_on_client(client_users, global_model, epochs=1):
    model = tf.keras.models.clone_model(global_model)
    model.set_weights(global_model.get_weights())

    X = []

    for user_id, imgs in client_users.items():
        for img_path in imgs:
            X.append(preprocess_image(img_path))

    X = np.array(X)

    model.compile(optimizer="adam", loss="mse")
    model.fit(X, X, epochs=epochs, verbose=0)

    return model.get_weights()

def average_weights(weight_list):
    avg_weights = []

    for weights in zip(*weight_list):
        avg_weights.append(np.mean(weights, axis=0))

    return avg_weights

print("Loading dataset...")
users = load_users(DATASET_PATH)

print("Building model...")
model = build_model()

print("Applying Federated Learning...")
client_data = split_data(users)

local_weights = []

for client in client_data:
    w = train_on_client(client, model)
    local_weights.append(w)

global_weights = average_weights(local_weights)
model.set_weights(global_weights)


R = create_projection()
templates = {}

print("Preparing templates...")

for user_id, imgs in users.items():
    X = np.stack([preprocess_image(p) for p in imgs])
    emb = model.predict(X)
    if DP_NOISE > 0:
        noise = np.random.normal(0, DP_NOISE, emb.shape)
        emb = emb + noise
    mean_emb = np.mean(emb, axis=0)

    ct = generate_ct(mean_emb, R)
    templates[user_id] = ct


