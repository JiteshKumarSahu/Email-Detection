from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
email= ["Win Money Now",
        "Meeting Schedule Tommorow",
        "Project Link",
        "Claim your free Price",
        "Free Lottery Tiket"]
label=['Spam','Normal','Normal','Spam','Spam']
tfidf=TfidfVectorizer()
x=tfidf.fit_transform(email)
model=MultinomialNB()
model.fit(x,label)
test=tfidf.transform(['Price win'])
print(model.predict(test))
