#!/usr/bin/env bash
# Lanca e acompanha as escalas intermediarias da v2: B5 (6 GPUs = 2 nos x 3 GPUs) e B4
# (2 GPUs, num no) JUNTAS, sozinho. Preparada em 14/11/2026. Pode ser iniciada com a B3 ainda
# rodando: o alimentador espera a B3 de cada arquitetura ter todas as celulas submetidas e poe
# B4/B5 na fila logo atras do ultimo job da B3. Mesmo protocolo da B1-B3 (mesmo codigo conferido
# pelo sha256, mesmas 10 sementes, 200 epocas, lote 96 por GPU, LR x sqrt(N), mesmas
# 9.216 / 59.904 imagens por epoca). So entra quando chamada por aqui: o vigia antigo e o
# run_b3 continuam vendo so B1..B3.
#
#   v2/run_b5.sh             verifica tudo e inicia o alimentador em segundo plano
#                            (sobrevive ao logout; rodar de novo nao duplica nada)
#   v2/run_b5.sh status      andamento de B1..B5: celulas prontas, na fila, em FALHA
#   v2/run_b5.sh verificar   so as checagens (inclui o pedido de 2 nos x 3 GPUs ao Slurm)
#                            + simulacao do proximo ciclo (nao submete)
#   v2/run_b5.sh parar       para o alimentador (os jobs ja submetidos continuam)
#   v2/run_b5.sh reabrir     tira a marca FALHA dos blocos da B5 (B4: v2/run_b4.sh reabrir)
#
# Ordem (por arquitetura): termina o que faltar de B1..B3; depois a B5 (1 job de 6 GPUs rodando
# + 1 na fila) e a B4 PREENCHENDO as 2 GPUs que sobram da cota de 8 (um bloco por vez enquanto a
# B5 precisar de vagas; depois, regras normais). B4/B5 so sao submetidas com o codigo identico
# ao da B1. Para sozinho quando B1..B5 acabam. Log: logs/run_b5.log
exec "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/baterias/alimenta.sh" B5 "$@"
