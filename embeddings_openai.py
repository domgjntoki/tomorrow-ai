from langchain_openai import OpenAIEmbeddings   
from dotenv import load_dotenv
import numpy as np
import pandas as pd # Para mostrar os resultados de forma mais bonita
import scipy # Para calcular dados estatísticos para comparação
import os
from typing import List

load_dotenv()


def get_openai_embedding(user_query: str, model_name: str, chunks: List[str]):
    embeddings = OpenAIEmbeddings(api_key=os.getenv('OPENAI_API_KEY'), model=model_name)
    user_query_emb = embeddings.embed_query(user_query) # somente uma string
    chunks_emb = embeddings.embed_documents(chunks) # passo uma lista
    chunk_similarities = [np.dot(chunk_emb, user_query_emb) for chunk_emb in chunks_emb]

    return chunk_similarities


# text-emebding-small, text-embedding-3-large, ada v2, gecko v2
# Chunks do README.md do projeto Reactive-Resume
chunks = ["![Reactive Resume](https://i.imgur.com/FFc4nyZ.jpg)", 
          "![App Version](https://img.shields.io/github/package-json/version/AmruthPillai/Reactive-Resume?label=version)", 
          "[![Docker Pulls](https://img.shields.io/docker/pulls/amruthpillai/reactive-resume)](https://hub.docker.com/repository/docker/amruthpillai/reactive-resume)", 
          "[![GitHub Sponsors](https://img.shields.io/github/sponsors/AmruthPillai)]("
            "![Crowdin](https://badges.crowdin.net/reactive-resume/localized.svg)",
            "[![Discord](https://img.shields.io/discord/1173518977851473940?label=discord&link=https%3A%2F%2Fdiscord.gg%2FhzwkZbyvUW)](https://discord.gg/hzwkZbyvUW)",
            "# Reactive Resume",
            "### [Go to App](https://rxresu.me/) | [Docs](https://docs.rxresu.me/)",
            "## Description",
            "Reactive Resume is a free and open-source resume builder that simplifies the process of creating, updating, and sharing your resume. With zero user tracking or advertising, your privacy is a top",
            "priority. The platform is extremely user-friendly and can be self-hosted in less than 30 seconds if you wish to own your data completely.",
            "It's available in multiple languages and comes packed with features such as real-time editing, dozens of templates, drag-and-drop customisation, and integration with OpenAI for enhancing your",
            "writing.",
            "You can share a personalised link of your resume to potential employers, track its views or downloads, and customise your page layout by dragging-and-dropping sections. The platform also supports",
            "various font options and provides dozens of templates to choose from. And yes, there's even a dark mode for a more comfortable viewing experience.",
            "Start creating your standout resume with Reactive Resume today!"]

three_large =  get_openai_embedding("What is Reactive Resume?", "text-embedding-3-large", chunks)
tree_small = get_openai_embedding("What is Reactive Resume?", "text-embedding-3-small", chunks)
ada_v2 = get_openai_embedding("What is Reactive Resume?", "text-embedding-ada-002", chunks)

# get a variance array of the similarities
variance = np.var([three_large, tree_small, ada_v2], axis=0)

# Get the average of the similarities
average = np.mean([three_large, tree_small, ada_v2], axis=0)


# Now, print the similarities, using pandas, and add the variance, average order by variance
df = pd.DataFrame({"Chunks": chunks, "3-Large": three_large, "Small": tree_small, "Ada": ada_v2, "Variance": variance, "Average": average})
df.sort_values(by="Variance", ascending=False, inplace=True)
print("Resultados de todos os modelos:")
print(df)

# Print the variance of each model
print("\nVariance of each model:")
print(f"Variance of 3-Large: {np.var(three_large)}")
print(f"Variance of Small: {np.var(tree_small)}")
print(f"Variance of Ada: {np.var(ada_v2)}")

#Print the skewness of each model
print(f"\nSkewness of each model:")
print(f"Skewness of 3-Large: {scipy.stats.skew(three_large)}")
print(f"Skewness of Small: {scipy.stats.skew(tree_small)}")
print(f"Skewness of Ada: {scipy.stats.skew(ada_v2)}")

# Print the range of the similarities, min max of each model
print(f"\nRange of similarities:")
print(f"3-Large: {np.min(three_large)} - {np.max(three_large)}")
print(f"Small: {np.min(tree_small)} - {np.max(tree_small)}")
print(f"Ada: {np.min(ada_v2)} - {np.max(ada_v2)}")

# Print the top 5 of each model, show the chunks, the model name only
# Get top 5 from each model, using the index of the max value
tree_large = np.argsort(three_large)[::-1][:5]
tree_small = np.argsort(tree_small)[::-1][:5]
ada_v2 = np.argsort(ada_v2)[::-1][:5]

df_top = pd.DataFrame({"3-Large": [chunks[i] for i in tree_large], "Small": [chunks[i] for i in tree_small], "Ada": [chunks[i] for i in ada_v2]}, 
                      index=['TOP 1', 'TOP 2', 'TOP 3', 'TOP 4', 'TOP 5'])

print(f"\nTOP 5:")
print(df_top)

# Now, print the bottom 5 of each model, show the chunks, the model name only
tree_large = np.argsort(three_large)[:5]
tree_small = np.argsort(tree_small)[:5]
ada_v2 = np.argsort(ada_v2)[:5]

df_bottom = pd.DataFrame({"3-Large": [chunks[i] for i in tree_large], "Small": [chunks[i] for i in tree_small], "Ada": [chunks[i] for i in ada_v2]},
                          index=['BOTTOM 1', 'BOTTOM 2', 'BOTTOM 3', 'BOTTOM 4', 'BOTTOM 5'])

print(f"\nBOTTOM 5:")
print(df_bottom)

# SEGUE ABAIXO A ANÁLISE DOS RESULTADOS OBTIDOS, E A SAÍDA DO CÓDIGO
"""
Saída do código:
-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=
Resultados de todos os modelos:
                                               Chunks   3-Large     Small       Ada  Variance   Average
4   [![Discord](https://img.shields.io/discord/117...  0.096959  0.112535  0.703771  0.079780  0.304422
9   priority. The platform is extremely user-frien...  0.128508  0.134975  0.713449  0.075203  0.325644
13  various font options and provides dozens of te...  0.169783  0.098565  0.712536  0.075179  0.326961
11                                           writing.  0.163977  0.144033  0.732891  0.074535  0.346967
7                                      ## Description  0.210402  0.236547  0.768054  0.066018  0.405001
10  It's available in multiple languages and comes...  0.167607  0.214391  0.696423  0.057132  0.359474
6   ### [Go to App](https://rxresu.me/) | [Docs](h...  0.400494  0.254657  0.771737  0.047385  0.475629
3   [![GitHub Sponsors](https://img.shields.io/git...  0.437661  0.356196  0.769678  0.031982  0.521178
12  You can share a personalised link of your resu...  0.355693  0.412232  0.738170  0.028413  0.502032
2   [![Docker Pulls](https://img.shields.io/docker...  0.509563  0.496358  0.789864  0.018321  0.598595
1   ![App Version](https://img.shields.io/github/p...  0.565283  0.568326  0.825344  0.014856  0.652984
14  Start creating your standout resume with React...  0.676467  0.748593  0.904593  0.009064  0.776551
5                                   # Reactive Resume  0.763708  0.871854  0.947000  0.005660  0.860854
0   ![Reactive Resume](https://i.imgur.com/FFc4nyZ...  0.717073  0.783888  0.894431  0.005349  0.798464
8   Reactive Resume is a free and open-source resu...  0.723324  0.736154  0.848712  0.003173  0.769397

Variance of each model:
Variance of 3-Large: 0.054679907383862573
Variance of Small: 0.06892376113261103
Variance of Ada: 0.005902489637434208

Skewness of each model:
Skewness of 3-Large: 0.1771114453865521
Skewness of Small: 0.41325577015052
Skewness of Ada: 0.680113250143868

Range of similarities:
3-Large: 0.09695940453749224 - 0.7637077796823357
Small: 0.09856542993878775 - 0.8718538676247696
Ada: 0.6964234593638554 - 0.9469997267155976

TOP 5:
                                                 3-Large                                              Small                                                Ada
TOP 1                                  # Reactive Resume                                  # Reactive Resume                                  # Reactive Resume
TOP 2  Reactive Resume is a free and open-source resu...  ![Reactive Resume](https://i.imgur.com/FFc4nyZ...  Start creating your standout resume with React...
TOP 3  ![Reactive Resume](https://i.imgur.com/FFc4nyZ...  Start creating your standout resume with React...  ![Reactive Resume](https://i.imgur.com/FFc4nyZ...
TOP 4  Start creating your standout resume with React...  Reactive Resume is a free and open-source resu...  Reactive Resume is a free and open-source resu...
TOP 5  ![App Version](https://img.shields.io/github/p...  ![App Version](https://img.shields.io/github/p...  ![App Version](https://img.shields.io/github/p...

BOTTOM 5:
                                                    3-Large                                              Small                                                Ada
BOTTOM 1  [![Discord](https://img.shields.io/discord/117...  ![App Version](https://img.shields.io/github/p...  [![Docker Pulls](https://img.shields.io/docker...
BOTTOM 2  priority. The platform is extremely user-frien...  [![Discord](https://img.shields.io/discord/117...  [![Discord](https://img.shields.io/discord/117...
BOTTOM 3                                           writing.  ![Reactive Resume](https://i.imgur.com/FFc4nyZ...  ![Reactive Resume](https://i.imgur.com/FFc4nyZ...
BOTTOM 4  It's available in multiple languages and comes...  [![GitHub Sponsors](https://img.shields.io/git...  [![GitHub Sponsors](https://img.shields.io/git...
BOTTOM 5  various font options and provides dozens of te...  [![Docker Pulls](https://img.shields.io/docker...  ![App Version](https://img.shields.io/github/p...
-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=-=

Comparação dos modelos:
Para comparar os modelos, utilizamos algumas métricas estatísticas, como a variância, a assimetria e a média dos valores de similaridade. 
A variância é uma medida de dispersão dos valores, enquanto a assimetria é uma medida de simetria dos valores. A média é a média aritmética dos valores.

Para comparar, vamos analisar alguns chunks:
- Maior variância: [![Discord](https://img.shields.io/discord/1173518977851473940?label=discord&link=https%3A%2F%2Fdiscord.gg%2FhzwkZbyvUW)](https://discord.gg/hzwkZbyvUW)
    Podemos notar que o chunk com maior variância é o número 4, que é o chunk com o texto do Discord.
    Isso indica que o chunk do discord tem bastante diferença entre os modelos, sendo o modelo Ada o que mais se destaca, mostrando que ele 
    acredita que o chunk do Discord é mais relevante para a query do que os outros modelos.
- Menor variância: Reactive Resume is a free and open-source resume builder...
    O chunk com menor variância é o número 8, que é a descrição do projeto Reactive Resume.
    Isso indica que os modelos concordam que esse chunk é relevante para a query, pois a variância é baixa.
    Também podemos notar que o chunk está no top 5 de todos os modelos, mostrando que ele é relevante para a query.
- Top 1 por unanimidade: # Reactive Resume
    O chunk # Reactive Resume é o top 1 de todos os modelos, mostrando que todos concordam que esse chunk é o mais relevante para a query.
    Isso indica que o chunk é muito relevante para a query e que todos os modelos concordam com isso.
- Chunk com menor similaridade de acordo com os modelos: [![Discord](https://img.shields.io/discord/1173518977851473940?label=discord&link=https%3A%2F%2Fdiscord.gg%2FhzwkZbyvUW)](https://discord.gg/hzwkZbyvUW)
    O chunk, em quase todos os modelos, possui similaridade bem baixa. Sendo o número 2 no modelo 3-Large e Ada, e o número 1 no modelo Small.
    Ele também é o com a menor média entre todos os chunks.
    Isso indica que o chunk não é relevante para a query, de acordo com os modelos.

Agora, vamos analisar cada modelo separadamente, comparando as métricas estatísticas:
- Variância:
    - 3-Large: 0.054679907383862573
    - Small: 0.06892376113261103
    - Ada: 0.005902489637434208
    Podemos notar que o modelo Ada tem a menor variância, indicando que os valores de similaridade estão mais próximos da média.
    Já o modelo Small tem a maior variância, indicando que os valores estão mais dispersos.

    Isso indica que o modelo ADA não consegue diferenciar muito bem os chunks, dando valores próximos de similaridade, independente do chunk.
    Já o Small e o 3-Large conseguem diferenciar melhor os chunks, dando valores mais distintos de similaridade.

- Skewness (assimetria):
    - 3-Large: 0.1771114453865521
    - Small: 0.41325577015052
    - Ada: 0.680113250143868
    Podemos notar que o modelo 3-Large tem a menor assimetria, indicando que os valores estão mais simétricos.
    Já o modelo Ada tem a maior assimetria, indicando que os valores estão mais assimétricos.

    Isso é uma análise interessante, pois parece ser um bom indicativo da qualidade do modelo.
    O 3-Large, sendo o modelo maior, mais avançado, tem assimetria menor, indicando que os valores estão mais simétricos.
    Já o Ada, é um modelo da séria gpt-3, que é um modelo mais simples.
- Range (intervalo):
    - 3-Large: 0.09695940453749224 - 0.7637077796823357
    - Small: 0.09856542993878775 - 0.8718538676247696
    - Ada: 0.6964234593638554 - 0.9469997267155976
    Podemos notar que o modelo Ada tem o menor range, indicando que os valores estão mais próximos.
    Já o modelo Small tem o maior range, indicando que os valores estão mais distantes.

    Isso indica que o modelo Ada para os chunks e query passados, não consegue diferenciar muito bem os chunks, dando valores próximos de similaridade, independente do chunk.
    Já o Small e o 3-Large conseguem diferenciar melhor os chunks, dando valores mais variados de similaridade.
"""
