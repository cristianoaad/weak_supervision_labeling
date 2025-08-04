import argparse
import yaml
from src.weak_labeling import process_and_save_data

def main(config_path):

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    print(f"Executando o weak labeling")
    process_and_save_data(config)
    print("Weak Labeling concluído.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline de aplicação de weak labeling.")
    parser.add_argument("--config", default="config.yaml", help="Caminho para o arquivo de configuração.")
    args = parser.parse_args()
    main(args.config)
