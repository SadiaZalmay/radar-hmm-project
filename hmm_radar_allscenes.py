# Libraries and the dataset
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import RadarPointCloud
import numpy as np
import matplotlib.pyplot as plt
from hmmlearn import hmm
import pandas as pd
import os

# Loading the dataset
nusc = NuScenes(version='v1.0-mini', dataroot=r"C:\Users\sadia\Downloads\v1.0-mini (1)", verbose=True)

# File to save my results
output_file = "radar_predictions.csv"
results = []

# Looping through every driving scene, collect each frame's radar
# positions, write them into a single (x,y) for each frame and then train a 
# simple Hidden Markov Model on that sequence. Lastly, we predict the next position
# and save the last position with the predicted next position for each scene we have.
for i, scene in enumerate(nusc.scene):
    print(f"Processing Scene {i+1}/{len(nusc.scene)}: {scene['name']}")

    token = scene['first_sample_token'] #Getting the string ID from dataset for the first frame in this scene
    positions_over_time = [] #array to get the positions for each frame

    while token: #going through all non-empty string id's scenes
        sample = nusc.get('sample', token) #Getting the sample record for that token (timestamps, sensor data, tokens, next)
        radar_token = sample['data']['RADAR_FRONT'] #get the radar front for that sensor data we found
        radar_path = nusc.get_sample_data_path(radar_token) #converting the radar token to an actual file path to get data from disk

        # Load radar points
        try:
            pc = RadarPointCloud.from_file(radar_path) # build a radarpointcloud object with raw data arrays/
        except Exception as e:
            print(f"Error loading radar file {radar_path}: {e}")
            break

        pts = pc.points.T #array with rows being points and col are the features of points
        if pts.shape[0] > 0: #skipping frames that have no radar points
            positions_over_time.append(pts[:, :2]) #get only x,y coordinates (get 2d positions per frame)

        # move to next frame
        token = sample['next']

    # skip the empty scenes
    if len(positions_over_time) == 0:
        print(f"Skipping Scene {i} (no radar points)")
        continue

    # Get mean of all points in each frameand stack them into a Numpy array of shape (Number of frames with points, 2)
    # summarise each frame by the average x,y position so we have a fixed-length per-frame observation sequence.
    obs = np.array([np.mean(frame, axis=0) for frame in positions_over_time])

    # === Train HMM ===
    #Creating the Guassian HMM Model object 
    # 3 number of hidden states, diagonal covariance matrix, 100 number of EM iteration for training
    # choose a simple HMM with Gaussian emissions to model sequences of 2D observations; n_components controls model complexity.
    model = hmm.GaussianHMM(n_components=3, covariance_type="diag", n_iter=100)
    model.fit(obs) #train the HMM parameters using observation sequence
    hidden_states = model.predict(obs) # find the most likely hidden state sequence for the observation
    #this tells you which hidden state the model thinks the system was in at each frame.

    # === Predict next position ===
    # figure out which hidden state the current (last) observation belongs to
    next_state = model.predict(obs[-1].reshape(1, -1))
    # use the mean location of the inferred state as the predicted next (x , y)
    predicted = model.means_[next_state][0]

    # === Save results ===
    results.append({
        "scene_index": i,
        "scene_name": scene["name"],
        "true_last_x": obs[-1, 0],
        "true_last_y": obs[-1, 1],
        "predicted_next_x": predicted[0],
        "predicted_next_y": predicted[1]
    })

# Save all results to CSV 
df = pd.DataFrame(results)
df.to_csv(output_file, index=False)
print(f"\nSaved predictions for {len(results)} scenes to {output_file}")

# visualize the firs scene 
if len(results) > 0:
    plt.figure(figsize=(6, 6))
    plt.plot(obs[:, 0], obs[:, 1], 'bo-', label='True Path (Last Scene)')
    plt.scatter(predicted[0], predicted[1], color='red', label='Predicted Next')
    plt.xlabel('X')
    plt.ylabel('Y')
    plt.title('HMM Tracking on Radar Data - Last Scene')
    plt.legend()
    plt.show()

#Yayyyy!>