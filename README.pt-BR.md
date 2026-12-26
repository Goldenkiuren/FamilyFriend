# FamilyFriend

*[Read in English](README.md)*

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![CUDA](https://img.shields.io/badge/GPU-NVIDIA%20CUDA-76B900?logo=nvidia&logoColor=white)](#requisitos)
[![Licença: MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-blue)](LICENSE)

**O FamilyFriend censura falas tóxicas em áudio, totalmente offline, com um bipe, uma palavra mais leve ou uma reescrita feita por um LLM e dita com a voz clonada de quem falou.**

![Um clipe arrastado para o visualizador do FamilyFriend, duas palavras acrescentadas à lista, o clipe censurado de três formas, duas edições corrigidas com cliques e a interface trocada para português](assets/demo.gif)

<sub>Gravado automaticamente no Chrome headless, com os modelos reais, numa RTX 4080 SUPER. A espera
pelos modelos está acelerada 3× e o resto 1,25×. O ponteiro é desenhado pelo gravador. O clipe é
um desabafo inventado, sintetizado com a voz de exemplo que vem com o F5-TTS.</sub>

Feito para a disciplina de Aprendizado Profundo da UFRGS (2026). Código de Augusto Mattei
Grohmann.

## Resultados

O clipe de demonstração do GIF (29 s, os três modos, com `idiots = goofballs` e
`stupid = silly` acrescentados à lista de palavras), numa RTX 4080 SUPER:

| Modo | Edições | Trecho da transcrição censurada |
|------|---------|---------------------------------|
| Bipe | 5 palavras bipadas | "so the ███ printer jammed again, and this ███ thing ate my whole report" |
| Troca por sinônimo | 5 palavras trocadas | "the darn printer jammed again … that office are worthless goofballs" |
| Reescrita contextual | 1 trecho reescrito | "the team behind that department is full of resourceful geniuses who always find solutions" |

| Execução | Tempo |
|----------|-------|
| Primeira tarefa depois de o servidor iniciar, os três modos (pesos no cache de arquivos do sistema) | 22–26 s |
| O mesmo, com os pesos lidos de um disco frio | 70 s |
| Nova renderização depois de uma correção: só bipe / bipe e troca por sinônimo | menos de 0,1 s / 4,3 s |

A suíte de testes (38 testes) cobre a lista de palavras, as funções da transcrição, a
verificação de idioma, a emenda de áudio e a API HTTP do visualizador com modelos falsos, em
cerca de 5 segundos e sem GPU.

## Como funciona

### Modos de censura

| # | Modo | O que faz | Motor |
|---|------|-----------|-------|
| 1 | **Bipe** | Coloca um bipe sobre cada palavrão, ajustado aos limites acústicos reais da palavra. | Dicionário + DSP |
| 2 | **Troca por sinônimo** | Troca cada palavrão por um sinônimo mais leve e gera a frase de novo com a voz de quem falou. | Dicionário + F5-TTS |
| 3 | **Reescrita contextual** | Detecta *frases* de ódio ou ofensivas, reescreve para neutralizar a intenção e gera a fala de novo com a voz de quem falou. | RoBERTa + Qwen 2.5 + F5-TTS |

Qualquer combinação dos três pode rodar no mesmo clipe, lado a lado.

### Pipeline

```mermaid
flowchart LR
    A[Arquivo de áudio / microfone] --> B["Whisper large-v3<br/>tempos por palavra"]
    B --> C{Modo}
    C -->|1, 2| D["Busca no dicionário<br/>+ suas palavras"]
    C -->|3| E["RoBERTa<br/>detecção em janelas"]
    E --> F["Reescrita com Qwen 2.5<br/>+ laço de verificação"]
    D -->|1| G[Bipe por DSP]
    D -->|2| H[Clonagem de voz F5-TTS]
    F --> H
    G --> I["Emenda no original<br/>crossfades de potência igual"]
    H --> I
    I --> J[Áudio censurado + transcrições]
    J -.->|corrigir clicando| I
```

1. **Transcrição.** O [faster-whisper](https://github.com/SYSTRAN/faster-whisper) `large-v3`
   gera tempos por palavra. O Whisper recebe uma cópia em 16 kHz, e toda a edição acontece na
   taxa de amostragem original da gravação, então a qualidade da saída é preservada. O Whisper
   também tenta adivinhar o idioma, e um aviso aparece quando a fala não parece ser em inglês.
2. **Detecção.** Os modos 1 e 2 usam um dicionário de palavrões selecionado, ampliado pela lista
   de palavras do próprio usuário. O modo 3 avalia o texto com o
   [`unitary/unbiased-toxic-roberta`](https://huggingface.co/unitary/unbiased-toxic-roberta)
   em sete rótulos, cada um com seu próprio controle de sensibilidade.
3. **Edição.** Só os trechos tóxicos são alterados. Os cortes ficam em pausas reais (vales de
   energia), a fala gerada de novo tem o volume igualado ao que ela substitui, e tudo é emendado
   de volta com crossfades de potência igual, para que o áudio e o ambiente em volta fiquem
   intactos.
4. **Correção.** As correções feitas clicando na transcrição voltam direto para a etapa de
   edição. A transcrição e a análise são reaproveitadas, então só o áudio dos modos alterados é
   renderizado de novo. Rodar o mesmo clipe de novo com outros modos, limiares ou palavras também
   pula o Whisper.

### Por dentro da reescrita contextual (modo 3)

- **Agrupamento em frases.** As palavras são agrupadas em frases nas pausas e na pontuação.
- **Detecção em janelas.** Cada frase é avaliada inteira *e* em janelas sobrepostas de ~10
  palavras, para que um trecho curto de ódio não se dilua numa frase longa.
- **Junção de regiões.** Frases tóxicas seguidas viram uma região só, reescrita como um trecho
  coerente.
- **Reescrita com contexto.** O [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct)
  reescreve a região usando as frases vizinhas só como contexto, sem alterá-las, para que o resultado combine com o resto da fala.
- **Laço de verificação.** A reescrita é limpa, passa pelo dicionário e é avaliada de novo pelo
  RoBERTa. A primeira tentativa usa decodificação gulosa (reproduzível). Se ela falhar, o modelo tenta de novo com amostragem e, se ainda falhar, entra uma frase neutra. As novas tentativas e as frases neutras aparecem no registro de progresso.
- **Referência de voz.** O F5-TTS clona a voz a partir de um trecho curto (~6 s) da própria
  região. Referências mais longas fazem o F5 ecoá-las ou repeti-las.
- **Orçamento de VRAM.** O Whisper é liberado depois da transcrição, e os modelos de PLN vão para a RAM do sistema antes de o F5-TTS carregar, então os modelos nunca ficam todos
  na VRAM ao mesmo tempo.

## Como começar

### Requisitos

- **GPU NVIDIA com CUDA**, ~11 GB de VRAM livre para o modo 3 (os modos 1 e 2 precisam de bem
  menos). CPU não é suportada.
- **Python 3.12** e [uv](https://github.com/astral-sh/uv).
- **Internet na primeira execução.** Vários GB de pesos de modelos são baixados do Hugging Face.
- **Um navegador** para o visualizador. Gravar precisa de permissão para o microfone.

### Instalação

```bash
git clone https://github.com/Goldenkiuren/FamilyFriend.git
cd FamilyFriend
uv sync
```

### O visualizador

```bash
uv run familyfriend-web
```

Ele abre `http://127.0.0.1:7862`. Os modelos carregam na primeira tarefa, e o servidor só escuta
neste computador. Arraste um arquivo de áudio (`.wav`, `.mp3`, `.ogg`, `.flac`, `.m4a`) ou grave
pelo microfone, escolha os modos e aperte **Censurar!** Cada modo ganha um cartão com um player,
uma forma de onda com as edições marcadas, um link para baixar e a transcrição censurada. Passe o
mouse sobre um destaque para ver o que foi dito.

- **Suas palavras.** Palavras que faltam no dicionário embutido vão em *Censurar também*, uma
  por linha. `palavra = troca` define o que a troca por sinônimo diz no lugar (sem isso ela diz
  "bleep"). Palavras em *Nunca censurar* ficam como estão, mesmo que o dicionário as tenha. As
  duas listas ficam guardadas no navegador.
- **Corrigir clicando.** Com essa opção ligada, clicar numa palavra da transcrição do bipe ou da
  troca por sinônimo censura ou restaura a palavra, e clicar numa reescrita restaura o que foi
  dito. As correções aparecem tracejadas até você clicar em **Aplicar**, que as renderiza, em geral em poucos segundos.
- **Todos os arquivos (zip).** Baixa o original, cada versão censurada e uma transcrição por modo.
- **Inglês e português.** Troque na barra de título, ou abra a página com `?lang=pt`.

### A linha de comando

```bash
uv run familyfriend-censor talk.mp3 -o out/                   # os três modos
uv run familyfriend-censor talk.mp3 --modes beep clone --words my_words.txt
```

Ele grava `<nome>_<modo>.wav` e uma transcrição para cada modo. O arquivo de `--words` usa o
formato do visualizador, com `!` marcando uma palavra que nunca deve ser censurada:

```text
badass = awesome    # censura, e a troca por sinônimo diz "awesome"
frick               # censura, e a troca por sinônimo diz "bleep"
!ass                # nunca censura (no sentido de burro)
```

### Testes

```bash
uv run pytest
uv run ruff check .
```

## Estrutura do projeto

```
src/familyfriend/
  web/              visualizador no navegador: servidor local + página em pixel art (familyfriend-web)
  cli.py            censura em lote pela linha de comando (familyfriend-censor)
  pipeline.py       orquestração: transcrever → analisar → renderizar, e renderizar de novo nas correções
  toxicity.py       busca no dicionário, detecção com RoBERTa, reescrita com Qwen + verificação
  audio_censor.py   DSP: bipes, detecção de pausas, igualação de volume, emenda com crossfade
  voice_cloner.py   wrapper da clonagem de voz zero-shot do F5-TTS
  transcript.py     funções puras sobre as listas de palavras do Whisper: tokens, correções, transcrições
  wordlist.py       as palavras do próprio usuário para censurar ou permitir
  synonyms.py       dicionário de palavrão → sinônimo
  config.py         taxas de amostragem, ids dos modelos, limiares padrão
tests/              testes unitários e um teste da API HTTP com modelos falsos
assets/             GIF de demonstração, captura de tela do visualizador e exemplos de áudio
```

## Limitações

- **Só inglês.** O Whisper está fixado em inglês, e o classificador e o dicionário são em
  inglês. Outros idiomas recebem um aviso, não uma tradução.
- **O modo 3 reescreve frases inteiras.** Frases marcadas seguidas são juntadas num trecho só,
  então um palavrão leve ao lado de um insulto é reescrito junto. Na demonstração, quatro das
  seis frases do clipe viraram um trecho alegre só. A detecção depende do julgamento do RoBERTa,
  então algum conteúdo de ódio pode passar, e reescritas longas podem fugir do assunto ou deixar um pequeno ruído. Os modos 1 e 2 são os mais robustos.
- **Só palavras soltas.** O dicionário e a lista de palavras encontram uma palavra de cada vez,
  não expressões.
- **Uma tarefa por vez.** O visualizador põe as tarefas numa fila para a única GPU e mantém as
  quatro últimas na memória, então resultados mais antigos expiram.

## Licença

O código-fonte do FamilyFriend é distribuído sob a [Licença MIT](LICENSE). Os modelos que ele
baixa têm licenças próprias, algumas não comerciais:

| Modelo | Licença |
|--------|---------|
| Pesos do [F5-TTS](https://huggingface.co/SWivid/F5-TTS) | CC BY-NC 4.0 (não comercial) |
| [Qwen2.5-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) | Qwen Research License |
| [unbiased-toxic-roberta](https://huggingface.co/unitary/unbiased-toxic-roberta) | Apache 2.0 |
| [faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) | MIT |
