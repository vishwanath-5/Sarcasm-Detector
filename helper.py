import torch 
import pickle
from transformers import AutoTokenizer

model = pickle.load(open('model1.pkl', 'rb'))

tokenizer = AutoTokenizer.from_pretrained("google-bert/bert-base-uncased")

def predict(text):
    model.eval()
    inputs = tokenizer(text, max_length=100, truncation=True, padding='max_length', return_tensors='pt')
    with torch.no_grad():
        prediction = model(inputs['input_ids'].squeeze(1), inputs['attention_mask'].squeeze(1)).squeeze(1)
    return prediction.round().item()


