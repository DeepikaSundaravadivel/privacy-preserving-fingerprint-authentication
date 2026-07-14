import os
import numpy as np
import pickle
from model import preprocess_image, load_users, build_model, create_projection, generate_ct

DATASET_PATH = "data/FVC2002/DB1"

print("Loading users...")
users = load_users(DATASET_PATH)

print("Building model...")
model = build_model()

print("Creating projection...")
R = create_projection()

templates = {}

print("Generating templates...")

for user_id, imgs in users.items():
    X = np.stack([preprocess_image(p) for p in imgs])
    emb = model.predict(X)
    ct = generate_ct(emb, R)
    templates[user_id] = ct

print("Saving files...")

# Save templates
with open("templates.pkl", "wb") as f:
    pickle.dump(templates, f)

# Save projection matrix
np.save("projection.npy", R)

print("Done ✅")