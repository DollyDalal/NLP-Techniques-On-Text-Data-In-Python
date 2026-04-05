# 🧠 NLP TECHNIQUES ON TEXT DATA USING PYTHON 📚

---

## 🚀 INTRODUCTION

**Natural Language Processing (NLP)** is a field of Artificial Intelligence that helps computers understand, interpret, and work with human language.

👉 It is used in:

* 💬 Chatbots
* 🔍 Search engines
* 😊 Sentiment analysis
* 🌐 Language translation

---

## 🔹 WHAT IS TEXT DATA? 📝

Text data is **unstructured data** like:

* Sentences
* Paragraphs
* Reviews
* Tweets

👉 It needs preprocessing before analysis.

---

## 🔧 NLP TECHNIQUES

---

### 1️⃣ Tokenization 🔪

### 💡 What is it?

Breaking text into smaller parts (words/sentences)

```python
from nltk.tokenize import word_tokenize

text = "NLP is amazing!"
tokens = word_tokenize(text)
print(tokens)
```

👉 Output: `['NLP', 'is', 'amazing', '!']`

---

### 2️⃣ Stop Words Removal 🚫

### 💡 What is it?

Removing common words like **is, the, and**

```python
from nltk.corpus import stopwords

stop_words = set(stopwords.words('english'))
words = [w for w in tokens if w.lower() not in stop_words]
print(words)
```

---

### 3️⃣ Stemming 🌱

### 💡 What is it?

Reducing words to root form

```python
from nltk.stem import PorterStemmer

ps = PorterStemmer()
stemmed = [ps.stem(w) for w in words]
print(stemmed)
```

👉 Example: *playing → play*

---

### 4️⃣ Lemmatization 📖

### 💡 What is it?

Converting words to meaningful base form

```python
from nltk.stem import WordNetLemmatizer

lemmatizer = WordNetLemmatizer()
lemmatized = [lemmatizer.lemmatize(w) for w in words]
print(lemmatized)
```

👉 Example: *better → good*

---

### 5️⃣ Part of Speech (POS) Tagging 🏷️

### 💡 What is it?

Identifying grammar roles

```python
import nltk

pos_tags = nltk.pos_tag(tokens)
print(pos_tags)
```

👉 Example: noun, verb, adjective

---

### 6️⃣ Named Entity Recognition (NER) 🏢

### 💡 What is it?

Finding names of people, places, etc.

```python
from nltk import ne_chunk

ner = ne_chunk(pos_tags)
print(ner)
```

---

### 7️⃣ Bag of Words (BoW) 👜

### 💡 What is it?

Converts text into numerical form

```python
from sklearn.feature_extraction.text import CountVectorizer

cv = CountVectorizer()
X = cv.fit_transform(["I love NLP", "NLP is fun"])
print(X.toarray())
```

---

### 8️⃣ TF-IDF 📊

### 💡 What is it?

Measures importance of words

```python
from sklearn.feature_extraction.text import TfidfVectorizer

tfidf = TfidfVectorizer()
X = tfidf.fit_transform(["I love NLP", "NLP is fun"])
print(X.toarray())
```

---

## 🔥 NLP PIPELINE 🔄

👉 Steps followed in NLP:

1. 📥 Collect text data
2. 🧹 Clean & preprocess
3. 🔪 Tokenize
4. 🚫 Remove stopwords
5. 🌱 Stemming/Lemmatization
6. 🔢 Convert to numbers (BoW / TF-IDF)
7. 🤖 Apply ML model

---

## 🧰 LIBRARIES USED

* 🐼 pandas
* 🧠 nltk
* 🤖 scikit-learn

---

## ✅ CONCLUSION

✔ NLP helps computers understand human language
✔ Preprocessing improves accuracy
✔ Techniques like TF-IDF and BoW convert text into usable format

---

## 🎯 FINAL TIP

> “Text is messy, NLP makes it meaningful” ✨

---
