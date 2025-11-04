
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.neighbors import KNeighborsClassifier
import numpy as np

# 3. create 3 groups of small sentences in english
# Group S: Sports
sentences_s = [
    "The team won the championship game.",
    "He scored a goal in the last minute.",
    "She is a professional basketball player.",
    "The olympics are held every four years.",
    "Football is a popular sport worldwide.",
    "He hit a home run to win the game.",
    "The boxer trained hard for the fight.",
    "The swimmer broke the world record.",
    "The marathon is a test of endurance.",
    "The tennis match was very exciting.",
    "The fans cheered for their favorite team.",
    "The athlete received a gold medal.",
    "The coach devised a new strategy.",
    "The game went into overtime.",
    "The referee made a controversial call.",
    "The stadium was packed with spectators.",
    "The team is currently on a winning streak.",
    "The player suffered an injury during the match.",
    "The sport requires a lot of skill and dedication.",
    "The world cup is a major international tournament.",
    "The athlete is sponsored by a major brand.",
    "The team is hoping to make the playoffs.",
    "The player was traded to another team.",
    "The sport is governed by a set of rules.",
    "The team has a strong defense.",
    "The player is known for his powerful serve.",
    "The sport is enjoyed by people of all ages.",
    "The team is looking to bounce back from a recent loss.",
    "The player announced his retirement from the sport.",
    "The sport has a rich history and tradition."
]

# Group I: Science and Innovation
sentences_i = [
    "The new discovery could revolutionize medicine.",
    "Scientists are working on a cure for the disease.",
    "The company is investing in research and development.",
    "The new technology is expected to be a game-changer.",
    "The scientist published her findings in a prestigious journal.",
    "The innovation has the potential to solve a major problem.",
    "The team is developing a new algorithm.",
    "The experiment yielded some surprising results.",
    "The new material is stronger and lighter than anything before.",
    "The company has filed a patent for its new invention.",
    "The scientist received a Nobel prize for his work.",
    "The new technology is still in its early stages of development.",
    "The innovation is expected to have a major impact on society.",
    "The team is working on a project to colonize Mars.",
    "The new discovery has opened up a new field of research.",
    "The company is a leader in innovation.",
    "The scientist is a pioneer in her field.",
    "The new technology is designed to be more efficient.",
    "The innovation is based on a breakthrough in science.",
    "The team is using artificial intelligence to solve complex problems.",
    "The new discovery could have a major impact on our understanding of the universe.",
    "The company is committed to innovation and continuous improvement.",
    "The scientist is a world-renowned expert in his field.",
    "The new technology is designed to be more user-friendly.",
    "The innovation has the potential to create new industries.",
    "The team is working on a project to develop a new source of energy.",
    "The new discovery has challenged our existing understanding of science.",
    "The company is known for its innovative products.",
    "The scientist is a role model for aspiring scientists.",
    "The new technology is designed to be more sustainable."
]

# Group A: Animals and Pets
sentences_a = [
    "The dog is a loyal and friendly companion.",
    "The cat is a popular choice for a pet.",
    "The veterinarian is trained to care for animals.",
    "The zoo is home to a wide variety of animals.",
    "The wildlife photographer captured a stunning image of a lion.",
    "The animal shelter is looking for homes for its residents.",
    "The pet owner is responsible for the well-being of their animal.",
    "The dog loves to play fetch in the park.",
    "The cat enjoys napping in the sun.",
    "The veterinarian gave the dog its vaccinations.",
    "The zoo has a new exhibit featuring penguins.",
    "The wildlife photographer traveled to Africa to see the animals.",
    "The animal shelter is a non-profit organization.",
    "The pet owner should provide their animal with food, water, and shelter.",
    "The dog is a great walking companion.",
    "The cat is a very independent animal.",
    "The veterinarian can provide advice on pet care.",
    "The zoo is a popular destination for families.",
    "The wildlife photographer has won numerous awards for his work.",
    "The animal shelter is always in need of volunteers.",
    "The pet owner should make sure their animal gets enough exercise.",
    "The dog is a very intelligent animal.",
    "The cat is a very playful animal.",
    "The veterinarian can perform surgery on animals.",
    "The zoo has a breeding program for endangered species.",
    "The wildlife photographer is a passionate advocate for conservation.",
    "The animal shelter provides a safe and caring environment for animals.",
    "The pet owner should take their animal to the veterinarian for regular check-ups.",
    "The dog is a very social animal.",
    "The cat is a very curious animal."
]

# Create a DataFrame
data = {
    "sentence": sentences_s + sentences_i + sentences_a,
    "group": ["S"] * 30 + ["I"] * 30 + ["A"] * 30
}
df = pd.DataFrame(data)

# 4. use a tokenizer to transform each sentence of the dataset to an embedded vector
model = SentenceTransformer('all-MiniLM-L6-v2', device='cpu')
embeddings = model.encode(df["sentence"].tolist())

# 5. use k-mean algorithm to classify the dataset into 3 groups
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
df["kmean_group_id"] = kmeans.fit_predict(embeddings)

# check the success rate of knn
def get_cluster_labels(df):
    cluster_labels = {}
    for i in range(3):
        # Find the most frequent original group in each cluster
        major_group = df[df['kmean_group_id'] == i]['group'].mode()[0]
        cluster_labels[i] = major_group
    return cluster_labels

cluster_labels = get_cluster_labels(df)
df['kmean_group_label'] = df['kmean_group_id'].map(cluster_labels)

correct_predictions = (df['group'] == df['kmean_group_label']).sum()
success_rate = correct_predictions / len(df)
print(f"K-Means Clustering Success Rate: {success_rate:.2f}")

# 6. from now on, use the knn group id column as the label for KNN classification
X_train = embeddings
y_train = df["kmean_group_id"]

# 7. generate 20 new random sentences
new_sentences = [
    "The quarterback threw a touchdown pass.",
    "The scientist discovered a new planet.",
    "My dog loves to chase squirrels.",
    "The basketball team is on a winning streak.",
    "The new AI is a major breakthrough.",
    "My cat is very affectionate.",
    "The soccer player scored a hat-trick.",
    "The new drug could save millions of lives.",
    "I saw a deer in the forest.",
    "The baseball game was rained out.",
    "The new rocket is designed for deep space exploration.",
    "My hamster loves to run on its wheel.",
    "The hockey team made it to the finals.",
    "The new gene-editing technology is very promising.",
    "I have a pet snake.",
    "The golfer hit a hole-in-one.",
    "The new quantum computer is incredibly powerful.",
    "My bird can talk.",
    "The swimmer won a gold medal.",
    "The new vaccine is highly effective."
]
new_embeddings = model.encode(new_sentences)

# 8, 9, 10. classify using KNN with K=2, 3, 4
results = {"sentence": new_sentences}
for k in [2, 3, 4]:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    predictions = knn.predict(new_embeddings)
    predicted_labels = [cluster_labels[p] for p in predictions]
    results[f"K={k}"] = predicted_labels
    
    print(f"\n--- KNN Classification with K={k} ---")
    display_df = pd.DataFrame({'Sentence': new_sentences, 'Assigned Group': predicted_labels})
    print(display_df)


# 11. display a table for each new sentence and a column for each K
print("\n--- Final Results ---")
final_df = pd.DataFrame(results)
print(final_df)
