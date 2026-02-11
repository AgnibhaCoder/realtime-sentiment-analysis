import re

max_nb_words=20000
max_sequence_length=50

def clean_text(text):
    text=text.lower()
    text=re.sub(r'@[A-Za-z0-9_]+',' ',text)
    text=re.sub(r'https?://\S+',' ',text)
    text=re.sub(r'\s+',' ',text)
    return text.strip()
