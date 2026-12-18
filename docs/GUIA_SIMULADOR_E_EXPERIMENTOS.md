# Guia: rodar o simulador do café e os experimentos do Ψ0

Este guia é o ponto de partida para quem quer rodar, no próprio computador, o G1 + Dex3 no MuJoCo com a cena do café e repetir os experimentos com o Ψ0. Ele junta o que está espalhado pelas pastas `psi0/` e diz em que ordem ler. Os detalhes de cada etapa continuam nos READMEs de cada pasta, que estão linkados ao longo do texto.

Os caminhos entre `<>` são seus: troque pelo que existir na sua máquina.

## O que você precisa

São duas máquinas, ou uma só se ela tiver GPU.

- **Máquina do simulador.** Qualquer computador com Python 3.10 ou mais novo. Não precisa de GPU: o MuJoCo renderiza sem tela com `MUJOCO_GL=egl`.
- **Máquina do modelo.** Uma GPU NVIDIA com pelo menos ~8 GB livres para servir o Ψ0 (numa A100 cada bloco leva ~0,24 s). Para treinar, conte com bem mais memória e algumas horas de GPU.

Quando as duas são máquinas diferentes, o simulador fala com o modelo por um túnel SSH. O servidor escuta só em `127.0.0.1`, então não fica exposto na rede:

```bash
ssh -f -N -L <porta>:127.0.0.1:<porta> <usuario>@<maquina-com-gpu>
```

## Mapa da pasta `psi0/`

| pasta | para que serve | leia |
|---|---|---|
| `psi0/cena/` | cena do café no MuJoCo (G1 + Dex3, caneca, jarra, coador, pote e colher nas medidas reais) e a cena da Task 3 do paper | [psi0/README.md](../psi0/README.md) |
| `psi0/base/` | Ψ0 base sem ajuste: baixar os pesos, servidor e cliente de malha fechada `rodar_mujoco.py` | [psi0/base/README.md](../psi0/base/README.md) |
| `psi0/finetune/` | experimentos de ajuste fino: gerar demos no simulador, converter para LeRobot, treinar, servir e avaliar | [psi0/finetune/README.md](../psi0/finetune/README.md) |
| `psi0/task3/` | checkpoint público da Task 3 do paper, em replay e em malha fechada | [psi0/task3/README.md](../psi0/task3/README.md) |

## 1. Preparar o simulador

```bash
git clone https://github.com/i2ca/prometheus-vla
cd prometheus-vla
git checkout psi0-er1            # é a branch que tem a pasta psi0/ completa
python -m venv .venv-sim && source .venv-sim/bin/activate
pip install mujoco==3.13.0 numpy scipy opencv-python pandas pyarrow
```

O `ffmpeg` precisa estar no PATH para gerar os vídeos das câmeras.

Para ver se a cena abre, use o visualizador do próprio MuJoCo (precisa de tela):

```bash
python -m mujoco.viewer --mjcf=psi0/cena/cena_cafe_medidas.xml
```

O cliente `rodar_mujoco.py` só começa depois de conectar no servidor do modelo, então ele fica para o passo 3. Quando o servidor estiver no ar, `--janela` mostra a run em tempo real.

## 2. Preparar o Ψ0 na máquina com GPU

O passo a passo está em [psi0/base/README.md](../psi0/base/README.md), seções 1 a 3. Em resumo:

1. Baixe os pesos do `USC-PSI-Lab/psi-model` (VLM pré-treinado + action expert) para `<pesos>/pre` e `<pesos>/postpre`.
2. Clone o [Psi0](https://github.com/physical-superintelligence-lab/Psi0) e monte o ambiente com `uv`. Pegue o `uv.lock` do commit `47993ee`, porque o do HEAD está quebrado.
3. Para **treinar**, você também vai precisar de um checkout separado do Psi0 no commit `57b52b1` (o código de jan/2026). Os pesos foram feitos com esse código, e o HEAD muda duas contas sem avisar. Os servidores deste repo já corrigem isso para inferência, mas o treino usa o checkout antigo.

## 3. Primeiro experimento: Ψ0 base no café

É o jeito mais rápido de ver o modelo mexendo o robô na cena.

Na máquina com GPU:

```bash
CUDA_VISIBLE_DEVICES=0 PSI0_REPO=<clone do Psi0> PSI0_PESOS=<pesos> \
  <clone do Psi0>/.venv-psi/bin/python psi0/base/servidor_base.py 8777
```

Espere a linha `pronto: chunk 16 dim 36 ...`. Depois, na máquina do simulador (com o túnel da 8777 aberto, se forem máquinas diferentes):

```bash
cd psi0/base
MUJOCO_GL=egl python rodar_mujoco.py --out saida/ep01 --blocos 40 --copo 0.26 -0.20 --afasta 0.15 \
  --instrucao "the robot uses its right hand to pick up the white mug kept on the right side of the desk"
```

Em `saida/ep01/` ficam o `qpos.npz`, o `trace.json` (estado, ações e latência de cada bloco) e as imagens enviadas ao modelo. Sem ajuste fino, espere ver a mão chegar perto da caneca e não pegar. Está descrito no fim do README do `base`.

## 4. Experimentos de ajuste fino (pegar a caneca e pôr sob o coador)

Este é o fluxo completo de um experimento. Cada passo tem os comandos e as flags em [psi0/finetune/README.md](../psi0/finetune/README.md).

1. **Gerar demos** no simulador com `gera_demos.py`. São demos roteirizadas por cinemática inversa, sem modelo e sem teleoperação. A etapa 1 é pegar a caneca. A etapa 2 (`--humano --colocar`) é pegar e pôr sob o coador.
2. **Renderizar as câmeras** com `renderiza_cameras.py` (cabeça e os dois punhos).
3. **Converter para LeRobot v2.1** com `para_lerobot.py`. Só entram as demos aprovadas pelo critério físico (`aceita=true`).
4. **Treinar** na GPU com `treina.sh <dataset> <passos> <lote>`, apontando `PSI0_JAN`, `PSI0_VENV`, `PSI0_PESOS` e `DADOS` para as suas pastas.
5. **Servir o checkpoint** com `psi0/task3/servidor_task3.py <porta>`. A instrução que vale é a do `PSI0_INSTR` e precisa ser igual à gravada nas demos.
6. **Avaliar** com `avalia_ckpt.sh`. Ele abre o túnel, sorteia N posições da caneca, roda cada uma em malha fechada e passa o `audita.py` (critério estrito). Use `HOST=<alias ssh da máquina com GPU>`.
7. **Comparar com o replay cego** (`replay_cego.py`) nas mesmas posições. Se o checkpoint não ganhar com folga, o resultado não mostra que o modelo usa a câmera.

Para subir rápido um servidor do checkpoint da etapa 2 já treinado, o [psi0/serve_v24.sh](../psi0/serve_v24.sh) serve de modelo. Os caminhos dentro dele são os do servidor do laboratório, então ajuste `D` e `PSI0_CKPT` para os seus.

Números de referência (para saber se a sua run está no caminho certo): na etapa 1, o passo 4000 acertou 29 de 30 posições novas contra 11 de 30 do replay cego. Na etapa 2, o passo 10000 fez 10 de 10 colocações. As armadilhas já encontradas (campo de visão da câmera, polegar, região de sorteio) estão no fim do README do `finetune`. Vale ler antes de gastar GPU.

## 5. Task 3 do paper

Se você quer comparar com o checkpoint publicado (pegar a garrafa, girar e despejar no copo), siga [psi0/task3/README.md](../psi0/task3/README.md). Ele cobre o replay sobre os episódios gravados e a malha fechada na cena `cena_task3.xml`.

## 6. Robô real

O cliente `psi0/base/rodar_real.py` usa o mesmo protocolo do `rodar_mujoco.py --ft` e comanda o G1 pelo `UnitreeG1Dex3`. Ele só envia comandos com `--enviar`; sem isso é dry-run. Antes, rode `python psi0/base/teste_rodar_real.py`, que não precisa de robô. Rodar no robô exige alguém ao lado com o controle e combinar o uso do robô com o laboratório.

## O que ainda não está neste repositório

A cadeia do café completo (andar até a mesa, ligar a chaleira, pôr o pó, despejar e devolver a chaleira) e o orquestrador LLM que decide as etapas já rodam no simulador, mas os scripts ainda não foram enviados para cá. Quando forem, este guia ganha uma seção para eles.

## Problemas comuns

| sintoma | causa provável |
|---|---|
| a mão encosta na caneca e não fecha, ou o modelo faz movimentos sem sentido | servidor rodando o HEAD do Psi0 sem as correções; confira se ele imprime `final_layer_norm False` ao subir |
| `uv sync` falha no Psi0 | `uv.lock` do HEAD; use o do commit `47993ee` |
| o checkpoint parece bom, mas o replay cego empata | região de sorteio pequena demais; avalie numa região larga |
| caneca some da câmera da cabeça | y menor ou igual a -0,22 fica fora do campo de visão (54°) |
| a avaliação não conecta | túnel SSH fechado ou porta diferente entre servidor e cliente |
