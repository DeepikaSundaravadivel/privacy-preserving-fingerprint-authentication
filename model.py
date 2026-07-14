import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.metrics.pairwise import cosine_similarity
from PIL import Image
from glob import glob
IMG_SIZE = (128,128)
EMBED_DIM = 128
PROJECTION_DIM = 64
DATASET_PATH = "data/FVC2002/DB1"
def preprocess_image(path):
    img = Image.open(path).convert("L")
    img = img.resize(IMG_SIZE)
    arr = np.array(img).astype("float32")/255.0
    arr = np.expand_dims(arr,-1)
    return arr
def load_users(dataset_path):
    users = {}
    images = glob(os.path.join(dataset_path,"*.tif"))
    for img in images:
        name = os.path.basename(img)
        user_id = name.split("_")[0]
        if user_id not in users:
            users[user_id] = []
        users[user_id].append(img)
    return users
def build_model():
    inp = layers.Input(shape=(128,128,1))
    x = layers.Conv2D(32,3,activation="relu")(inp)
    x = layers.MaxPool2D()(x)
    x = layers.Conv2D(64,3,activation="relu")(x)
    x = layers.MaxPool2D()(x)
    x = layers.Conv2D(128,3,activation="relu")(x)
    x = layers.MaxPool2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(256,activation="relu")(x)
    emb = layers.Dense(EMBED_DIM)(x)
    out = layers.Lambda(lambda z: tf.math.l2_normalize(z,axis=1))(emb)
    model = models.Model(inp,out)
    return model
def create_projection():
    R = np.random.normal(size=(EMBED_DIM,PROJECTION_DIM))
    R = R/(np.linalg.norm(R,axis=0)+1e-8)
    return R
def generate_ct(embedding,R):
    proj = np.dot(embedding,R)
    ct = np.sign(proj)
    return ct
users = load_users(DATASET_PATH)
model = build_model()
R = create_projection()
templates = {}
print("Preparing templates...")
for user_id, imgs in users.items():
    X = np.stack([preprocess_image(p) for p in imgs])
    emb = model.predict(X)
    ct = generate_ct(emb,R)
    templates[user_id] = ct
print("System ready")
def authenticate_image(image_path,user_id,threshold=0.90):
    if user_id not in templates:
        raise ValueError("Invalid user")
    img = np.expand_dims(preprocess_image(image_path),0)
    emb = model.predict(img)
    #noise = np.random.normal(0, 0.05, emb.shape) #dp
    #emb = emb + noise
    ct = generate_ct(emb,R)
    stored = templates[user_id]
    sims = cosine_similarity(ct.reshape(1,-1),stored)
    sim = np.max(sims)
    return sim, sim>=threshold