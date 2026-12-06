# Clusterização urbana: vulnerabilidade hídrica nos municípios paulistas
 
Agrupamento dos municípios do estado de São Paulo em perfis de vulnerabilidade a crises hídricas, combinando renda, perdas na distribuição de água e exposição à seca.
 
Desenvolvido por Arthur Lima Hernandes, Eduardo Almeida Cavalcanti de Melo e Jéssica Miranda Carvalho.
 
## O projeto
 
A crise hídrica de 2014 e 2015 e o Marco Legal do Saneamento (Lei 14.026/2020) colocaram a segurança hídrica no centro da agenda pública. Os municípios, porém, não são vulneráveis pelos mesmos motivos: alguns têm renda baixa, outros perdem muita água na rede e outros enfrentam longos períodos sem chuva.
 
Este projeto agrupa 633 municípios paulistas em quatro perfis de vulnerabilidade, para apoiar a priorização de ações de saneamento (ODS 6). Os perfis são ordenados por um índice de vulnerabilidade (IV), em que C1 é o menos vulnerável e C4 o mais vulnerável.
 
### Dados
 
| Variável | Fonte | Período |
|---|---|---|
| Renda domiciliar per capita | Censo IBGE | 2022 |
| Índice de perdas na distribuição (IN049) | SNIS | 2020 a 2022 |
| Máximo de dias secos consecutivos (CDD) | MERGE/INPE | 2020 a 2024 |
 
Para a validação externa, usamos o racionamento declarado na PNSB 2017 (IBGE), o Índice de Segurança Hídrica Urbano (ISH-U, ANA), a população e a rede geral de água do Censo 2022.
 
### Método
 
1. Tratamento: remoção de dados ausentes e inconsistentes, estimativa do CDD ausente por média ponderada dos 5 vizinhos mais próximos (IDW), limite de valores extremos pelo IQR (Q3 + 1,5 × IQR) e padronização por z-score.
2. Agrupamento com K-Means++ e com o método hierárquico de Ward, com k = 4.
3. Ordenação dos grupos pelo IV = −z_renda + z_perdas + z_cdd.
4. Validação interna (Silhouette, Calinski-Harabasz, Davies-Bouldin, estabilidade por sementes e bootstrap) e externa (racionamento, ISH-U e tipo de manancial).
 
O trabalho tem duas etapas no mesmo notebook:
 
- Etapa anual: renda, perdas e CDD de 2022.
- Etapa multianual: mediana das perdas (2020 a 2022) e do CDD (2020 a 2024), com o limite do IQR aplicado ano a ano no CDD.
 
## Resultados
 
| | K-Means anual | K-Means multianual | Ward anual | Ward multianual |
|---|---|---|---|---|
| Silhouette | 0,390 | 0,353 | 0,297 | 0,311 |
| Davies-Bouldin | 1,004 | 1,079 | 1,251 | 0,985 |
| Tamanho dos grupos | 117, 136, 278, 102 | 115, 154, 276, 88 | 99, 152, 221, 161 | 85, 355, 149, 44 |
| p do racionamento | 0,0007 | 0,0058 | 0,0144 | 0,0115 |
 
Principais achados:
 
- Quatro perfis aparecem em todas as configurações, cada um puxado por uma dimensão diferente: C1 tem a maior renda, C2 tem a menor renda e pouca seca, C3 tem seca frequente com perdas baixas e C4 tem perdas muito altas (cerca de 46%).
- Os perfis têm geografia: o sul e o litoral formam um bloco de C2, o interior norte e oeste é de C3, e as maiores rendas se concentram na região metropolitana, em Campinas e no Vale do Paraíba. O C4 aparece em manchas dispersas.
- 538 dos 633 municípios (85,0%) mantêm o perfil entre a etapa anual e a multianual no K-Means (ARI de 0,645).
- O racionamento sobe com a vulnerabilidade: no K-Means multianual, 9,1% dos municípios do C4 relataram racionamento, contra 3,8% na média geral.
- O Ward concorda só em parte com o K-Means (ARI de 0,57) e gera grupos muito desiguais, por isso o K-Means é o modelo principal.
 
Limitações:
 
- O Silhouette entre 0,35 e 0,39 indica estrutura moderada: os perfis formam um contínuo, com fronteiras graduais.
- O resultado multianual depende do tratamento do CDD. Sem o limite do IQR por ano, a associação com o racionamento deixa de ser significativa (p = 0,53), porque a seca do Nordeste paulista passa a formar um grupo próprio.
- A renda é só de 2022, o racionamento da PNSB é de 2017 e o CDD foi estimado por IDW em 39 municípios.
 
![Perfis na etapa anual](figures/fig_mapa_clusters.png)
 
![Perfis na etapa multianual](figures/fig_m_mapa_clusters.png)
 
![Comparação entre as etapas](figures/fig_m_mapas_comparacao.png)
 
![Silhouette por cluster](figures/fig_m_silhouette_clusters.png)
 
![Validação externa](figures/fig_m_validacao.png)
 
## Estrutura do repositório
 
```
notebooks/   notebook principal (etapas anual e multianual) e, em arquivo/, a versão antiga
src/coleta/  scripts de coleta e tratamento dos dados de chuva por satélite
data/raw/    dados de entrada (SNIS, renda, coordenadas, PNSB, ISH-U, Censo)
data/processed/  bases intermediárias (CDD por município, base final)
results/     tabelas de resultado (clusters, centróides, sensibilidade)
figures/     figuras geradas pelo notebook
```
 
## Como executar
 
Requer Python 3.11 ou superior.
 
```
git clone https://github.com/DuAlmeida995/clusterizacao-urbana.git
cd clusterizacao-urbana
python -m venv .venv
.venv\Scripts\activate        # Windows (no Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook notebooks/clusterizacao-urbana_anual_e_multianual.ipynb
```
 
Execute as células em ordem (Run All). Os caminhos são relativos à pasta `notebooks/`, então o notebook deve ser aberto de dentro dela. As bases já estão em `data/`, e o notebook grava as figuras em `figures/` e as tabelas em `results/`.
 
Os scripts de `src/coleta` só são necessários para refazer a base de dias secos a partir dos dados do MERGE/INPE. Eles não precisam ser executados para reproduzir os resultados.
