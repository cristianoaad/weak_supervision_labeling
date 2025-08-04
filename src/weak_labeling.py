import re
import pandas as pd 
import os 
from snorkel.labeling import labeling_function, PandasLFApplier
from snorkel.labeling.model import LabelModel
import emoji 
from nltk.tokenize import word_tokenize 

# --- Constants for Classes --- 
ABSTAIN = -1
HATE = 0
SUGESTAO = 1 
ELOGIO = 2 
ENGAJAMENTO = 3 


# --- Data Processing Functions ---
def load_raw_data(path):
    return pd.read_parquet(path)

def clean_text(text):
    #This cleaning is more condensed and basic, cleaning noises (links, hashtags and user mentions), lowercasing the text and extracting emojis descriptions
    #This step is necessary to apply the labeling functions effectively and to supply the transformers models with clean input texts    
    
    if not isinstance(text, str): return "", []

    #Lowering Case
    text_cleaned = text.lower()

    # --- Removing noises ---

    #Removing emojis
    text_cleaned = emoji.replace_emoji(text_cleaned, replace='')

    #URLs and links
    text_cleaned = re.sub(r'http\S+|www\S+', '', text_cleaned)

    #User mentions
    text_cleaned = re.sub(r'@[a-zA-Z0-9_]+', '', text_cleaned)

    #Hashtags
    text_cleaned = re.sub(r'#\S+', '', text_cleaned)

    #Removing extra whitespace
    text_cleaned = re.sub(r'\s+', ' ', text_cleaned).strip()

    return text_cleaned

# --- Função Principal de Processamento ---
def process_and_save_data(config):
    """
    Complete pipeline: cleans the data, applies LFs, trains the Snorkel LabelModel,
    and saves a high-confidence dataset with hard labels.
    """
    print("--- Iniciando Processamento de Dados com Snorkel ---")
    df = load_raw_data(config['paths']['raw_data'])
    # Clean the text and extract timestamps
    df['cleaned_text'] = df['comment_text'].apply(clean_text)
    df = df.dropna(subset=['cleaned_text'])
    df = df[df['cleaned_text'].str.strip() != '']

    # --- Creating Labeling Functions - LFs ---

    # Priority 1: Phrases (higher precision, lower coverage)
    
    # Labeling function for "hate" using phrases
    @labeling_function()
    def lf_hate_phrases(x):
        return HATE if any(phrase in x.cleaned_text.lower() for phrase in config['params']['weak_labeling']['hate_phrases']) else ABSTAIN

    # Labeling function for "sugestao" using phrases
    @labeling_function()
    def lf_sugestao_phrases(x):
        return SUGESTAO if any(phrase in x.cleaned_text.lower() for phrase in config['params']['weak_labeling']['sugestao_phrases']) else ABSTAIN

    # Labeling function for "elogio" using phrases
    @labeling_function()
    def lf_elogio_phrases(x):
        return ELOGIO if any(phrase in x.cleaned_text.lower() for phrase in config['params']['weak_labeling']['elogio_phrases']) else ABSTAIN

    # Priority 2: Individual words (higher coverage, more noise)

    # Labeling function for "hate" using individual words
    @labeling_function()
    def lf_hate_words(x):
        # Usamos word boundaries (\b) para evitar matches parciais (ex: 'ruim' em 'ruimplicou')
        return HATE if any(re.search(r'\b' + re.escape(word) + r'\b', x.cleaned_text.lower()) for word in config['params']['weak_labeling']['hate_words']) else ABSTAIN

    # Labeling function for "sugestao" using individual words
    @labeling_function()
    def lf_sugestao_words(x):
        return SUGESTAO if any(re.search(r'\b' + re.escape(word) + r'\b', x.cleaned_text.lower()) for word in config['params']['weak_labeling']['sugestao_words']) else ABSTAIN

    # Labeling function for "elogio" using individual words
    @labeling_function()
    def lf_elogio_words(x):
        return ELOGIO if any(re.search(r'\b' + re.escape(word) + r'\b', x.cleaned_text.lower()) for word in config['params']['weak_labeling']['elogio_words']) else ABSTAIN

    # Contextual Engagement Detection with video title 
    @labeling_function()
    def lf_engajamento_contextual(x):
        try:
            # Clean and tokenize the video title
            title_words = set(word_tokenize(re.sub(r'[^\w\s]', '', x.title.lower())))
            # Tokenize the comment
            comment_words = set(word_tokenize(x.cleaned_text))
            
            # Se houver pelo menos uma palavra em comum (e não for uma stopword comum)
            common_words = title_words.intersection(comment_words)
            # Filtra palavras muito curtas ou comuns que podem dar falsos positivos
            meaningful_common_words = {word for word in common_words if len(word) > 3}
            
            if len(meaningful_common_words) > 0:
                return ENGAJAMENTO
        except Exception:
            # Ignora erros se o título ou comentário for inválido
            pass
        return ABSTAIN
    
    # Apply the labeling functions
    lfs = [
        # First, the high precision rules (phrases)
        lf_hate_phrases,
        lf_sugestao_phrases,
        lf_elogio_phrases,
        # Then the higher coverage rules (words)
        lf_hate_words,
        lf_sugestao_words,
        lf_elogio_words,
        # At last, the contextual engagement detection
        lf_engajamento_contextual,
    ]

    # Create the PandasLFApplier
    applier = PandasLFApplier(lfs=lfs)
    #Apply the labeling functions to the DataFrame
    L_train = applier.apply(df=df)

    # Train the Snorkel LabelModel
    print("Treinando o Label Model do Snorkel...")
    label_model = LabelModel(cardinality=len(config['snorkel_params']['classes']), verbose=True)
    label_model.fit(L_train=L_train, n_epochs=1000, log_freq=100, seed=123)

    # Generate Probabilistic Labels
    print("Gerando rótulos probabilísticos...")
    probs = label_model.predict_proba(L=L_train)

    # Add the max probability and hard label to the DataFrame
    classes = config['snorkel_params']['classes']
    df['label_prob'] = probs.max(axis=1)
    hard_label_indices = probs.argmax(axis=1)
    id2label = {i: label for i, label in enumerate(classes)}
    df['hard_label'] = [id2label[idx] for idx in hard_label_indices]

    print(f"\nAnálise do Snorkel concluída para {len(df)} comentários.")
    print("O DataFrame final contém o texto original e as novas colunas:")
    print("['cleaned_text', 'hard_label', 'label_prob']")


    # Save the processed DataFrame
    processed_path = config['paths']['processed_data']
    os.makedirs(os.path.dirname(processed_path), exist_ok=True)
    df.to_parquet(processed_path, index=False) # Usando Parquet como decidido
    print(f"Dataset completo com análise do Snorkel salvo em: {processed_path}")

