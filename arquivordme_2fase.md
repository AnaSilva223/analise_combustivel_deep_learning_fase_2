# Detecção de Combustível Adulterado em Tempo Real via Telemetria OBD-II e IA

Este repositório contém o código-fonte e as visualizações geradas para o trabalho final da disciplina de Laboratório de Inteligência Artificial. O projeto utiliza telemetria veicular (OBD-II) e técnicas de Deep Learning para detectar combustíveis adulterados.

## Estrutura do Projeto
* Arquivo principal em Python contendo o pipeline completo: pré-processamento, balanceamento (SMOTE), construção da rede neural híbrida (CNN 1D + MLP) e geração de matrizes de avaliação.
* Diretório de gráficos gerados pelo modelo demonstrando a ausência de overfitting e a taxa de acerto.

## Obtenção do Dataset
Os dados utilizados neste projeto são de domínio público e foram extraídos do dataset **obd2data** na plataforma Kaggle.
Para reproduzir os resultados, faça o download dos arquivos CSV com as leituras do scanner ELM327 na plataforma.

## Instruções para Reprodução
1. Clone este repositório para a sua máquina local.
2. Crie uma pasta chamada `dados_obd` no mesmo diretório do script Python.
3. Insira os arquivos CSV baixados dentro da pasta `dados_obd`.
4. Instale as bibliotecas necessárias utilizando o comando:
   `pip install pandas numpy scikit-learn imbalanced-learn tensorflow matplotlib seaborn`
5. Execute o script principal. O código irá carregar os dados via caminho relativo, aplicar a técnica SMOTE para lidar com o desbalanceamento das classes, treinar a arquitetura CNN+MLP por 30 épocas e gerar automaticamente os gráficos de avaliação na pasta correspondente.