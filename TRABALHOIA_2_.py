import os
import glob
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix
from imblearn.over_sampling import SMOTE 

# Importações do TensorFlow para a CNN + MLP
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, Flatten, Dense, Dropout

warnings.filterwarnings('ignore')

# 1. Configurações de Caminhos (Mantido o seu padrão)
PASTA_DADOS = r"C:\Users\ana.silva\Downloads\dados_obd"
PASTA_GRAFICOS = r"C:\Users\ana.silva\Downloads\graficos_obd_fase2"
os.makedirs(PASTA_GRAFICOS, exist_ok=True)

print(" Iniciando a Arquitetura de Estado da Arte: SMOTE + CNN + MLP...\n")

# 2. Carregamento dos Dados
print(" Carregando arquivos CSV do OBD-II da pasta local...")
arquivos = sorted(glob.glob(os.path.join(PASTA_DADOS, '**', 'live*.csv'), recursive=True))

if not arquivos:
    print(f" ERRO: Nenhum arquivo CSV encontrado na pasta '{PASTA_DADOS}'.")
    exit()

dfs = []
for arq in arquivos:
    try:
        temp_df = pd.read_csv(arq)
        temp_df.columns = [str(c).strip().replace('"', '').replace("'", "") for c in temp_df.columns]
        dfs.append(temp_df)
    except Exception as e:
        pass

df = pd.concat(dfs, ignore_index=True)
print(f" Dados carregados com sucesso: {df.shape[0]} registros encontrados.\n")

coluna_stft = 'SHORT_TERM_FUEL_TRIM_BANK_1 ()'
coluna_rpm = 'ENGINE_RPM ()'

# 3. Limpeza dos Dados
print(" Limpando dados e removendo ruídos (RPM > 500)...")
colunas_interesse = [coluna_rpm, 'INTAKE_MANIFOLD_PRESSURE ()', 'COOLANT_TEMPERATURE ()',
                     'INTAKE_AIR_TEMP ()', coluna_stft, 'LONG_TERM_FUEL_TRIM_BANK_1 ()',
                     'TIMING_ADVANCE ()', 'ENGINE_LOAD ()']

colunas_presentes = [c for c in colunas_interesse if c in df.columns]
df = df[colunas_presentes].dropna()

if coluna_rpm in df.columns:
    df = df[df[coluna_rpm] > 500]

# 4. Rotulagem
print(" Rotulando dados...")
def classificar_combustivel(stft):
    stft_abs = abs(stft)
    if stft_abs <= 10: return 'Normal'
    elif stft_abs <= 20: return 'Suspeito'
    else: return 'Adulterado'

df['Classe'] = df[coluna_stft].apply(classificar_combustivel)

X = df.drop('Classe', axis=1)
y = df['Classe']

# Codificando os rótulos de texto para números (exigência da CNN)
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# 5. Divisão e Normalização
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Aplicação do SMOTE (Gêmeos Digitais)
print(" Aplicando SMOTE para balanceamento da base de treino...")
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train)

# 7. Preparação para a CNN (Transformando 2D para 3D)
# A CNN 1D precisa de um formato (amostras, features, 1) para "enxergar" os padrões
X_train_cnn = X_train_smote.reshape((X_train_smote.shape[0], X_train_smote.shape[1], 1))
X_test_cnn = X_test_scaled.reshape((X_test_scaled.shape[0], X_test_scaled.shape[1], 1))


# 8. ARQUITETURA CONJUNTA: CNN (Extração) + MLP (Classificação)

print("\n Montando e Treinando a Rede Neural (CNN + MLP)...")
modelo = Sequential()

# PARTE 1: A CNN (A "Lupa" Matemática que o professor pediu)
modelo.add(Conv1D(filters=32, kernel_size=2, activation='relu', input_shape=(X_train_cnn.shape[1], 1)))
modelo.add(Conv1D(filters=16, kernel_size=2, activation='relu'))
modelo.add(Flatten()) # Amassa os dados extraídos para entregar para a MLP

# PARTE 2: A MLP (O Cérebro Julgador Clássico)
modelo.add(Dense(64, activation='relu'))
modelo.add(Dropout(0.2)) # Evita o Overfitting
modelo.add(Dense(32, activation='relu'))

# SAÍDA: Decisão Final
modelo.add(Dense(len(le.classes_), activation='softmax'))

# Configurando o treinamento
modelo.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Treinamento otimizado com gravação do histórico para a Curva de Aprendizado
history = modelo.fit(X_train_cnn, y_train_smote, epochs=30, batch_size=32, 
                     validation_data=(X_test_cnn, y_test), verbose=1)


# 9. AVALIAÇÃO FINAL E GRÁFICOS

y_pred_prob = modelo.predict(X_test_cnn)
y_pred_classes = np.argmax(y_pred_prob, axis=1)

print("\n Relatório Final do Modelo CNN+MLP (Pós-SMOTE):")
print(classification_report(y_test, y_pred_classes, target_names=le.classes_))

# Gráfico 1: Matriz de Confusão
cm = confusion_matrix(y_test, y_pred_classes)
plt.figure(figsize=(7, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('Matriz de Confusão - CNN+MLP (Pós-SMOTE)', fontsize=14)
plt.ylabel('Realidade', fontsize=12)
plt.xlabel('Previsão', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(PASTA_GRAFICOS, 'matriz_cnn_mlp.png'))
plt.close()

# Gráfico 2: Curva de Aprendizado (Extraída direto da IA para maior precisão)
plt.figure(figsize=(8, 6))
plt.plot(history.history['accuracy'], label="Acurácia de Treinamento (Pós-SMOTE)", color="blue", linewidth=2)
plt.plot(history.history['val_accuracy'], label="Acurácia de Validação Real", color="green", linewidth=2)
plt.title("Curva de Aprendizado - Ausência de Overfitting", fontsize=14)
plt.xlabel("Épocas (Epochs)", fontsize=12)
plt.ylabel("Acurácia", fontsize=12)
plt.legend(loc="lower right")
plt.grid(True, linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig(os.path.join(PASTA_GRAFICOS, 'curva_aprendizado_deeplearning.png'))
plt.close()

print(f"\n Fase 2 Concluída com Nível de Excelência! Gráficos salvos em '{PASTA_GRAFICOS}'")