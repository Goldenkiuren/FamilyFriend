// Interface text in English and Portuguese. Transcripts are not translated: the
// pipeline works on English speech. Server log lines are matched against the
// pipeline's known messages; anything else is shown as sent.

const plural = (n, one, many) => (n === 1 ? one : many).replace("{n}", n);

export const STRINGS = {
  en: {
    subtitle: "KEEP IT CLEAN!",
    titlebar: "familyfriend: 3 ways to censor speech",
    device: "runs locally on {device}",
    noGpu: "no CUDA GPU found",
    serverDown: "Can't reach the FamilyFriend server.",
    serverHint: "Start it with <code>python -m familyfriend.web</code> and reload this page.",
    drop: "Drop an audio file here<br>or click to pick one",
    noPreview: "can't preview this format, but the server may still read it",
    record: "\u25CF Record from mic",
    stopRecording: "\u25A0 Stop recording ({time})",
    modes: "Censor modes",
    words: "Your words",
    wordsCount: "Your words ({n})",
    wordsHint: "Added to the built-in list for Beep and Synonym clone. One word per line; <code>word = swap</code> sets what the clone says.",
    wordsCensor: "Also censor",
    wordsAllow: "Never censor",
    sensitivity: "Rewrite sensitivity",
    sensitivityHint: "A sentence is rewritten when any label scores above its threshold. Lower is stricter.",
    off: "off",
    vad: "Voice filter (off for music or noise)",
    go: "Censor it!",
    progress: "Progress",
    consoleEmpty: "Pick a file or record yourself, then press Censor it!",
    waiting: "Waiting for audio...",
    ready: "Ready. Press Censor it!",
    recording: "Recording",
    uploading: "Uploading",
    censoring: "Censoring",
    refixing: "Re-rendering your fixes",
    queued: "Waiting for the GPU",
    failed: "Something went wrong (see the log)",
    notAudio: "That file isn't audio.",
    micError: "Can't open the microphone: {error}",
    clean: "Nothing to censor: already family friendly!",
    original: "Original",
    originalOf: "Original: {name}",
    startHint: "Drop or record some audio to start.",
    transcriptLater: "The transcript appears once it's censored.",
    noSpeech: "(no speech found)",
    said: 'said: "{text}"',
    nothing: "nothing to change",
    notEnglish: "sounds like {language}, not English",
    fix: "\u270E Fix by clicking",
    fixTitle: "Click words in Beep and Synonym clone to censor or restore them, or a rewrite to restore what was said",
    applyFixes: (n) => (n ? plural(n, "Apply {n} fix", "Apply {n} fixes") : "Click words to fix"),
    willCensor: "will be censored",
    willRestore: "will be restored",
    zip: "\u2913 All files (zip)",
    play: "Play {name}",
    waveform: "Waveform of the {name} audio",
    summary: {
      beep: (n) => plural(n, "{n} word beeped", "{n} words beeped"),
      clone: (n) => plural(n, "{n} word swapped", "{n} words swapped"),
      rewrite: (n) => plural(n, "{n} passage rewritten", "{n} passages rewritten"),
    },
    badge: { beep: "{n} beeped", clone: "{n} swapped", rewrite: "{n} rewritten" },
    modeInfo: {},
    labels: {},
  },
  pt: {
    subtitle: "FALE BONITO!",
    titlebar: "familyfriend: 3 jeitos de censurar a fala",
    device: "roda localmente na {device}",
    noGpu: "nenhuma GPU CUDA encontrada",
    serverDown: "Não foi possível conectar ao servidor do FamilyFriend.",
    serverHint: "Inicie com <code>python -m familyfriend.web</code> e recarregue a página.",
    drop: "Solte um arquivo de áudio aqui<br>ou clique para escolher",
    noPreview: "não dá para pré-visualizar este formato, mas o servidor talvez consiga ler",
    record: "\u25CF Gravar do microfone",
    stopRecording: "\u25A0 Parar gravação ({time})",
    modes: "Modos de censura",
    words: "Suas palavras",
    wordsCount: "Suas palavras ({n})",
    wordsHint: "Somadas à lista embutida do Bipe e da Troca por sinônimo. Uma palavra por linha; <code>palavra = troca</code> define o que a troca diz.",
    wordsCensor: "Censurar também",
    wordsAllow: "Nunca censurar",
    sensitivity: "Sensibilidade da reescrita",
    sensitivityHint: "Uma frase é reescrita quando algum rótulo passa do seu limite. Mais baixo é mais rígido.",
    off: "desl.",
    vad: "Filtro de voz (desligue para música ou ruído)",
    go: "Censurar!",
    progress: "Progresso",
    consoleEmpty: "Escolha um arquivo ou grave sua voz e aperte Censurar!",
    waiting: "Esperando um áudio...",
    ready: "Pronto. Aperte Censurar!",
    recording: "Gravando",
    uploading: "Enviando",
    censoring: "Censurando",
    refixing: "Refazendo com as suas correções",
    queued: "Esperando a GPU",
    failed: "Algo deu errado (veja o progresso)",
    notAudio: "Esse arquivo não é de áudio.",
    micError: "Não foi possível abrir o microfone: {error}",
    clean: "Nada para censurar: já está livre de palavrões!",
    original: "Original",
    originalOf: "Original: {name}",
    startHint: "Solte ou grave um áudio para começar.",
    transcriptLater: "A transcrição aparece depois da censura.",
    noSpeech: "(nenhuma fala encontrada)",
    said: 'dito: "{text}"',
    nothing: "nada a mudar",
    notEnglish: "parece {language}, não inglês",
    fix: "\u270E Corrigir clicando",
    fixTitle: "Clique nas palavras do Bipe e da Troca por sinônimo para censurar ou restaurar, ou numa reescrita para restaurar o que foi dito",
    applyFixes: (n) => (n ? plural(n, "Aplicar {n} correção", "Aplicar {n} correções") : "Clique nas palavras"),
    willCensor: "será censurada",
    willRestore: "será restaurado",
    zip: "\u2913 Todos os arquivos (zip)",
    play: "Tocar {name}",
    waveform: "Forma de onda do áudio {name}",
    summary: {
      beep: (n) => plural(n, "{n} palavra bipada", "{n} palavras bipadas"),
      clone: (n) => plural(n, "{n} palavra trocada", "{n} palavras trocadas"),
      rewrite: (n) => plural(n, "{n} trecho reescrito", "{n} trechos reescritos"),
    },
    badge: { beep: "{n} bipes", clone: "{n} trocas", rewrite: "{n} reescritas" },
    modeInfo: {
      beep: {
        label: "Bipe",
        engine: "dicionário + DSP",
        about: "Coloca um bipe sobre cada palavrão.",
      },
      clone: {
        label: "Troca por sinônimo",
        engine: "dicionário + F5-TTS",
        about: "Troca cada palavrão por uma palavra mais leve, na voz do próprio falante.",
      },
      rewrite: {
        label: "Reescrita contextual",
        engine: "RoBERTa + Qwen 2.5 + F5-TTS",
        about: "Reescreve frases de ódio para neutralizá-las, na voz do próprio falante.",
      },
    },
    labels: {
      toxicity: "Toxicidade geral",
      identity_attack: "Ataques de identidade",
      severe_toxicity: "Toxicidade severa",
      obscene: "Obscenidade",
      insult: "Insultos",
      threat: "Ameaças",
      sexual_explicit: "Conteúdo sexual",
    },
  },
};

export const LANGUAGES = Object.keys(STRINGS);

const PT_MODE_TAGS = { BEEP: "BIPE", CLONE: "TROCA", REWRITE: "REESCRITA" };

const WORD_ERRORS = {
  "put one word per line": "uma palavra por linha",
  "an allowed word (!) takes no replacement": "uma palavra permitida (!) não leva troca",
  "keep words under 40 characters": "use menos de 40 caracteres",
};

// The pipeline's progress messages (see familyfriend/pipeline.py, toxicity.py and
// audio_censor.py) and the word list's errors (wordlist.py).
const PT_LOG = [
  [/^Reusing the transcript from the last run of this clip\.$/,
    () => "Reaproveitando a transcrição da última execução deste áudio."],
  [/^Re-rendering with your fixes\.\.\.$/, () => "Refazendo o áudio com as suas correções..."],
  [/^\[REWRITE\] Loading the RoBERTa toxicity classifier\.\.\.$/,
    () => "[REESCRITA] Carregando o classificador de toxicidade RoBERTa..."],
  [/^\[REWRITE\] Loading the rewrite LLM \((.+)\)\.\.\.$/,
    (m) => `[REESCRITA] Carregando o LLM de reescrita (${m[1]})...`],
  [/^\[REWRITE\] Toxic passage in phrases (\d+)-(\d+); rewriting it\.\.\.$/,
    (m) => `[REESCRITA] Trecho tóxico nas frases ${m[1]}-${m[2]}; reescrevendo...`],
  [/^\[REWRITE\] Rewrite still toxic \(try (\d+)\/(\d+)\)\.$/,
    (m) => `[REESCRITA] A reescrita ainda é tóxica (tentativa ${m[1]}/${m[2]}).`],
  [/^\[REWRITE\] No clean rewrite found; using a neutral fallback sentence\.$/,
    () => "[REESCRITA] Nenhuma reescrita limpa; usando uma frase neutra."],
  [/^\[CLONE\] Regenerating (\d+) phrase\(s\) in the speaker's voice\.\.\.$/,
    (m) => `[TROCA] Refazendo ${m[1]} frase(s) na voz do falante...`],
  [/^\[REWRITE\] Speaking (\d+) rewrite\(s\) in the speaker's voice\.\.\.$/,
    (m) => `[REESCRITA] Falando ${m[1]} reescrita(s) na voz do falante...`],
  [/^\[(CLONE|REWRITE)\] Voice synthesis failed, so that part was beeped: (.*)$/,
    (m) => `[${PT_MODE_TAGS[m[1]]}] A síntese de voz falhou, então esse trecho levou um bipe: ${m[2]}`],
  [/^Words to (censor|allow), line (\d+): (.+)$/,
    (m) => `${m[1] === "censor" ? "Censurar também" : "Nunca censurar"}, linha ${m[2]}: ${WORD_ERRORS[m[3]] || m[3]}`],
  [/^Loading Whisper\.\.\. \(the first run downloads several GB\)$/,
    () => "Carregando o Whisper... (a primeira execução baixa vários GB)"],
  [/^Reloading Whisper\.\.\.$/, () => "Recarregando o Whisper..."],
  [/^Transcribing with Whisper \(VAD filter (on|off)\)\.\.\.$/,
    (m) => `Transcrevendo com o Whisper (filtro de voz ${m[1] === "on" ? "ligado" : "desligado"})...`],
  [/^\[REWRITE\] Scoring (\d+) phrase\(s\) for toxicity\.\.\.$/,
    (m) => `[REESCRITA] Avaliando a toxicidade de ${m[1]} frase(s)...`],
  [/^Loading F5-TTS voice cloning model\.\.\.$/, () => "Carregando o modelo de clonagem de voz F5-TTS..."],
  [/^\[(BEEP|CLONE|REWRITE)\] (\d+) occurrence\(s\) found\. Editing audio\.\.\.$/,
    (m) => `[${PT_MODE_TAGS[m[1]]}] ${m[2]} ocorrência(s) encontrada(s). Editando o áudio...`],
  [/^Done in ([\d.]+)s \((\d+) Hz, mono\)\.$/, (m) => `Pronto em ${m[1]}s (${m[2]} Hz, mono).`],
];

export function languageName(code, lang) {
  try {
    return new Intl.DisplayNames([lang], { type: "language" }).of(code) || code;
  } catch {
    return code;
  }
}

const NOT_ENGLISH = /^Warning: this sounds like '([\w-]+)' speech, not English\./;

export function translateLog(line, lang) {
  const foreign = line.match(NOT_ENGLISH);
  if (foreign) {
    const language = languageName(foreign[1], lang);
    return lang === "pt"
      ? `Aviso: isto parece fala em ${language.toLowerCase()}, não em inglês. O FamilyFriend só entende inglês, então espere falhas.`
      : `Warning: this sounds like ${language} speech, not English. FamilyFriend only understands English, so expect misses.`;
  }
  if (lang !== "pt") return line;
  for (const [pattern, render] of PT_LOG) {
    const match = line.match(pattern);
    if (match) return render(match);
  }
  return line;
}

export function format(template, vars = {}) {
  return template.replace(/\{(\w+)\}/g, (_, key) => (key in vars ? vars[key] : `{${key}}`));
}
