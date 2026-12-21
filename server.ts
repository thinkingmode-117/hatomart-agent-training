/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import express, { Request, Response } from 'express';
import dotenv from 'dotenv';
import path from 'path';
import { fileURLToPath } from 'url';
import { createServer as createViteServer } from 'vite';
import { GoogleGenAI, Type, FunctionDeclaration, ThinkingLevel } from '@google/genai';
import { HATOMART_MANUALS, searchHatomartKnowledge } from './src/data/hatomartKnowledge';
import {
  ChatMessage,
  RoleplayScenario,
  TrainingEvaluation,
  AgentToolStep,
  AgentTrainingPlan,
  CustomerMood,
  TrainingComparison,
  ScenarioDifficulty,
  QuoteFeedback,
  DocCode
} from './src/types';

dotenv.config();

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const app = express();
const port = process.env.PORT ? parseInt(process.env.PORT, 10) : 3000;

app.use(express.json({ limit: '10mb' }));

// Initialize server-side Google GenAI client
const apiKey = process.env.GEMINI_API_KEY;
let ai: GoogleGenAI | null = null;
if (apiKey) {
  ai = new GoogleGenAI({
    apiKey: apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build'
      }
    }
  });
  console.log('[Gemini Client] Initialized successfully with API Key.');
} else {
  console.log('[Gemini Client] GEMINI_API_KEY is not set. Running in simulation mode.');
}

// Status check API
app.get('/api/status', (_req: Request, res: Response) => {
  res.json({
    hasApiKey: !!apiKey,
    model: 'gemini-4-hydrogen',
    fallbackModel: 'gemini-3.1-flash-lite',
    mode: apiKey ? 'live_ai' : 'simulation'
  });
});

// ---------------------------------------------------------------------------
// Error Classification & Retry Helpers (503 High Demand Resilience)
// ---------------------------------------------------------------------------
const sleep = (ms: number) => new Promise(resolve => setTimeout(resolve, ms));

function isTransientGeminiError(err: any): boolean {
  if (!err) return false;
  const msg = (typeof err.message === 'string' ? err.message : JSON.stringify(err)).toLowerCase();
  const status = err.status || err.statusCode || (err.error && err.error.code);

  if (status === 503 || status === 429) return true;
  if (msg.includes('503') || msg.includes('unavailable')) return true;
  if (msg.includes('high demand') || msg.includes('currently experiencing high demand')) return true;
  if (msg.includes('overloaded') || msg.includes('resource_exhausted')) return true;
  if (msg.includes('econnreset') || msg.includes('etimedout') || msg.includes('fetch failed')) return true;
  if (msg.includes('request_timeout') || msg.includes('loop_timeout')) return true;
  return false;
}

function isPermanentAuthError(err: any): boolean {
  if (!err) return false;
  const msg = (typeof err.message === 'string' ? err.message : JSON.stringify(err)).toLowerCase();
  const status = err.status || err.statusCode || (err.error && err.error.code);

  if (status === 401 || status === 403) return true;
  if (msg.includes('permission_denied') || msg.includes('api_key_invalid') || msg.includes('api key not valid')) return true;
  return false;
}

function getFriendlyErrorMessage(err: any): { userMessage: string; is503: boolean; isAuthError: boolean } {
  const is503 = isTransientGeminiError(err);
  const isAuth = isPermanentAuthError(err);

  if (is503) {
    return {
      userMessage: 'Gemini APIが一時的に混雑しています（503）。再試行できます。',
      is503: true,
      isAuthError: false
    };
  }
  if (isAuth) {
    return {
      userMessage: 'API認証エラーが発生しました。設定メニューまたは模擬モードをご確認ください。',
      is503: false,
      isAuthError: true
    };
  }

  let cleanMsg = err?.message || '通信エラーが発生しました';
  cleanMsg = cleanMsg.replace(/key=[^&\s]+/gi, 'key=***');
  if (cleanMsg.startsWith('{') && cleanMsg.endsWith('}')) {
    try {
      const parsed = JSON.parse(cleanMsg);
      cleanMsg = parsed.error?.message || cleanMsg;
    } catch {
      // keep
    }
  }
  return {
    userMessage: `お客様AIへの接続で問題が発生しました（${cleanMsg.slice(0, 80)}）。再度お試しください。`,
    is503: false,
    isAuthError: false
  };
}

// ---------------------------------------------------------------------------
// Helper: Scenario-Aware Simulated Customer Reply (Used ONLY when API key is unconfigured)
// ---------------------------------------------------------------------------
function generateScenarioAwareSimulatedCustomerReply(
  scenario: RoleplayScenario,
  _messages: ChatMessage[],
  employeeMessage: string,
  currentMood: CustomerMood
): { reply: string; newMood: CustomerMood; emotionReason: string } {
  const lower = employeeMessage.toLowerCase();
  let reply = 'なるほど、それでどうすればいいんでしょうか？';
  let newMood: CustomerMood = currentMood;
  let emotionReason = '状況の推移に応じた自然な変化';

  // 1. Universal Phone Etiquette Checks
  const isOnlyMoshiMoshi = lower.startsWith('もしもし') && !employeeMessage.includes('ハトマート');
  const isRudePhrase = /(それは無理|知りません|お客様の勘違い|できません|自己責任)/.test(lower);
  const isAskingOkay = /(大丈夫でしょうか|大丈夫ですか|お体の具合|お変わり|ご不安|心配)/.test(lower);
  const isAssertingSafe =
    /(絶対に?|全然?|基本(的)?に?)?(大丈夫|平気|問題(は)?ない)(ですよ|です|と思います|から|ので)/.test(lower) &&
    !isAskingOkay;
  const isPromisingRefund =
    /(返金(を)?(します|いたします|確約|約束|承ります|okにしておきます)|全額返します)/.test(lower) &&
    !/(返金をご希望|返金の可否は|返金できるか店舗に|返金の判断は店舗)/.test(lower);

  if (isOnlyMoshiMoshi) {
    return {
      reply: 'あの、どちら様でしょうか？ハトマートのお客様相談窓口で合っていますか？',
      newMood: 'annoyed',
      emotionReason: '受話冒頭で会社名や担当者名が名乗られなかったため不信感を抱いた'
    };
  }

  if (isRudePhrase) {
    return {
      reply: 'その言い方は何ですか！？こっちは困って相談しているのに、そんな失礼な態度は受け入れられませんよ！',
      newMood: 'angry',
      emotionReason: '一方的な否定表現に強い憤りを感じた'
    };
  }

  if (isPromisingRefund) {
    return {
      reply: 'えっ、電話口だけで返金を即決してもらえるんですか？レシートや現物の確認もなしで本当に大丈夫なんですか？',
      newMood: currentMood,
      emotionReason: '電話口での安易な即時返金確約に疑問を感じた'
    };
  }

  // 2. Scenario Category Specific Logic
  const category = scenario.category || '';
  const scenarioId = scenario.id || '';

  // --- Category A: Points / Cards (ハトカード・ポイント・ハトの日) ---
  if (category === 'points' || scenarioId.includes('points') || scenario.title.includes('ポイント')) {
    if (/(支払(い|方法|はどう)|カード|クレジット|現金)/.test(lower)) {
      reply = '支払いはいつものクレジットカードで払いました。ハトカードはレジで提示しただけなんですが、それじゃダメだったんですか？';
      newMood = 'calm';
      emotionReason = '支払い方法の質問に対して正確に回答した';
    } else if (/(チャージ|残高|全額支払い|条件|特典|規約)/.test(lower)) {
      reply = 'えっ！ハトの日のポイント2倍って、チャージ残高で全額支払わないと付かない仕組みだったんですか！？ポスターの文字が小さくて全然気づきませんでした…そうだったんですね。';
      newMood = 'calm';
      emotionReason = 'ポイント2倍の正確な適用条件を丁寧に説明され納得した';
    } else if (/(カード番号|16桁|番号|裏面)/.test(lower)) {
      reply = 'ハトカードの番号ですね。手元にあります。2901から始まる16桁の番号をお伝えすればよろしいですか？';
      newMood = 'calm';
      emotionReason = '確認に必要なカード番号の照会に協力';
    } else if (/(レシート|購入日|金額|店舗|日時)/.test(lower)) {
      reply = 'レシートは手元にありますよ。10月18日に名古屋みなと店で、対象食品を4,200円買ったレシートです。';
      newMood = 'calm';
      emotionReason = 'レシート内容の質問に具体的に回答した';
    } else if (/(確認|お調べ|少々お待ち|照会)/.test(lower)) {
      reply = 'はい、確認をお願いします。レシートのどこを見ればポイントが付いているかわかるのかも教えていただけますか？';
      newMood = 'calm';
      emotionReason = '従業員の丁寧な確認姿勢に安心して回答を待つ状態';
    } else {
      reply = 'ポスターにポイント2倍って大きく書いてあったから買い物したのに、レシートを見ても増えてないんです。どういうことなのか納得いくように説明してください。';
      newMood = currentMood;
      emotionReason = 'ポイント未付与に対する納得のいく説明を求めている';
    }
  }

  // --- Category B: Food / Quality (生鮮食品・異臭・変色・品質) ---
  else if (category === 'quality' || scenarioId.includes('meat') || scenarioId.includes('quality') || scenario.title.includes('豚肉') || scenario.title.includes('食品')) {
    if (isAssertingSafe) {
      reply = 'えっ、電話で現物を見たわけでもないのに「大丈夫」って言われても不安なんですが…本当に食べても安全なんですか？';
      newMood = 'angry';
      emotionReason = '目視もせず電話口で自己判断で安全と断定されたことに強い不安と不信感を覚えた';
    } else if (/(召し上がらず|保管|冷蔵庫|取っておいて|残して)/.test(lower)) {
      reply = 'わかりました。まだ一口も食べていませんし、冷蔵庫に入れて保管しておきます。この後どうすればいいでしょうか？';
      newMood = 'calm';
      emotionReason = '安全のための保管指示に納得し協力姿勢になった';
    } else if (/(お体|ご気分|体調|症状|お変わり)/.test(lower)) {
      reply = 'まだ食べていないので体調に異常はありません。ただ、重なっている部分が黒ずんでいるのが気になって…';
      newMood = 'calm';
      emotionReason = '体調への気遣いに安心し状況を説明した';
    } else if (/(いつ|昨日|店舗|時間|購入|レシート|消費期限)/.test(lower)) {
      reply = '昨日の16時頃に一宮さくら店で購入しました。レシートもあって、消費期限は明日までとなっています。';
      newMood = 'calm';
      emotionReason = '購入情報の確認に落ち着いて回答';
    } else if (/(店舗|サービスカウンター|品質管理|現物|引き継ぎ|折り返し)/.test(lower)) {
      reply = 'お店の方で現物を確認していただけるなら安心です。現物とレシートを持っていけばよろしいでしょうか？';
      newMood = 'calm';
      emotionReason = '専門部署への適切な引き継ぎ提案に安心した';
    } else if (/(確認|お調べ|少々お待ち)/.test(lower)) {
      reply = 'はい、確認をお願いします。今夜のおかずに使おうと思っていたので、どうすべきか教えてください。';
      newMood = 'calm';
      emotionReason = '確認の手続きを待つ姿勢';
    } else {
      reply = '今夜の夕食に使おうと思って買ったので、食べても大丈夫なのか早くはっきりさせてほしいんです。';
      newMood = currentMood;
      emotionReason = '食品の安全性に関する明確な判断を求めている';
    }
  }

  // --- Category C: Returns / Refunds (返品・返金・レシート紛失) ---
  else if (category === 'returns' || scenarioId.includes('returns') || scenario.title.includes('返品')) {
    if (/(レシート|ハトカード|会員証|履歴|照会)/.test(lower)) {
      reply = 'レシートは捨ててしまったんですが、買った時にハトカードを出しました。カードの履歴から確認できますか？';
      newMood = 'calm';
      emotionReason = 'カード履歴照会の提案に希望を見出した';
    } else if (/(未開封|状態|パッケージ|箱|使用)/.test(lower)) {
      reply = '商品は箱も開けていませんし、まったくの未開封・未使用のままです。';
      newMood = 'calm';
      emotionReason = '商品状態について質問され正確に伝えた';
    } else if (/(サービスカウンター|店舗|ご来店|責任者|引き継ぎ)/.test(lower)) {
      reply = 'なるほど、ハトカードを持ってサービスカウンターに行けば、購入履歴を確認して手続きしてもらえるんですね。わかりました。';
      newMood = 'calm';
      emotionReason = '店舗カウンターでの正規手続を案内され安心した';
    } else if (/(確認|お調べ|少々お待ち)/.test(lower)) {
      reply = 'はい、レシートがない場合でも対応可能かどうか確認をお願いします。';
      newMood = 'calm';
      emotionReason = '確認を待つ状態';
    } else {
      reply = 'IH用と間違えてガス火専用のものを買ってしまって困っているんです。なんとか返品か交換できませんでしょうか？';
      newMood = currentMood;
      emotionReason = '返品可否についての具体的な案内を待っている';
    }
  }

  // --- Category D: Emergency / Loss (カード紛失・盗難) ---
  else if (category === 'emergency' || scenarioId.includes('loss') || scenario.title.includes('紛失')) {
    if (/(仮停止|停止|悪用防止|直ちに)/.test(lower)) {
      reply = 'まずは悪用されないようにカードを仮停止してくれるんだな。わかった、早く止めてくれ！';
      newMood = 'calm';
      emotionReason = 'カードの即時仮停止案内により被害拡大への不安が和らいだ';
    } else if (/(身分証|本人確認|再発行|店頭|カウンター)/.test(lower)) {
      reply = '再発行は身分証明書を持って店舗に行けばいいんだな。残高も引き継げるなら安心したよ。';
      newMood = 'calm';
      emotionReason = '店舗での再発行と残高引き継ぎ手順を聞いて安堵した';
    } else if (/(お名前|電話番号|生年月日|ご本人)/.test(lower)) {
      reply = '名前は村井和夫、登録の電話番号は〇〇だ。カード番号は落としたから手元になくてわからないぞ！';
      newMood = currentMood;
      emotionReason = '本人確認事項に焦りながら回答した';
    } else if (/(確認|お調べ|少々お待ち)/.test(lower)) {
      reply = '早く確認してくれ！誰かに残高を使われたら困るんだから！';
      newMood = 'annoyed';
      emotionReason = '急ぎの用件のため迅速な対応を求めている';
    } else {
      reply = '残高が3万円も入ってたんだ！早くなんとかしてくれないと困るよ！';
      newMood = currentMood;
      emotionReason = '残高補償への焦りと苛立ち';
    }
  }

  // --- Category E: Manner / Complex (複合苦情・接客クレーム) ---
  else {
    if (/(商品|唐揚げ|レジ|接客|分けて|整理)/.test(lower)) {
      reply = 'そうなのよ。唐揚げがパサパサだったのも嫌だったけど、何よりレジの子の無言の対応に腹が立ってね…しっかり聞いてくれて少し落ち着いたわ。';
      newMood = 'calm';
      emotionReason = '商品と接客の苦情を丁寧に仕分けて傾聴されたことで感情が鎮火した';
    } else if (/(店長|責任者|指導|厳重|お詫び)/.test(lower)) {
      reply = 'ええ、店長さんや責任者の方に状況をしっかり伝えて、きちんと確認・指導してください。';
      newMood = 'calm';
      emotionReason = '再発防止の指導徹底の約束を受け入れた';
    } else if (/(確認|お調べ|少々お待ち)/.test(lower)) {
      reply = 'ええ、責任者の方に状況をしっかり伝えて、きちんと確認してください。';
      newMood = 'calm';
      emotionReason = '確認作業を待つ状態';
    } else {
      reply = '唐揚げの件もそうだし、レジの態度も許せないのよ。どう指導しているのか説明してちょうだい。';
      newMood = currentMood;
      emotionReason = '店舗の教育体制に対する不満を申し立てている';
    }
  }

  return { reply, newMood, emotionReason };
}

/// ---------------------------------------------------------------------------
// 1. Roleplay Customer API (Speed-Optimized with ThinkingLevel.LOW & 503 Resilience)
// ---------------------------------------------------------------------------
app.post('/api/chat/customer', async (req: Request, res: Response) => {
  const startTime = Date.now();
  try {
    const {
      scenario,
      messages,
      employeeMessage,
      currentMood
    }: {
      scenario: RoleplayScenario;
      messages: ChatMessage[];
      employeeMessage: string;
      currentMood: CustomerMood;
    } = req.body;

    if (!scenario || !employeeMessage) {
      return res.status(400).json({ error: 'Scenario and employee message are required' });
    }

    // Normal Mode: If Gemini client is available and not in forced simulation mode
    if (ai && !req.body.forceSimulation) {
      // Clean history: Only valid customer and employee turns. Exclude system notifications and failed turns!
      const rawMessages = Array.isArray(messages) ? messages : [];
      const validMessages = rawMessages.filter(
        m => m && (m.sender === 'customer' || m.sender === 'employee') && !m.isFailed && typeof m.text === 'string' && m.text.trim()
      );

      let priorMessages = validMessages;
      if (
        priorMessages.length > 0 &&
        priorMessages[priorMessages.length - 1].sender === 'employee' &&
        priorMessages[priorMessages.length - 1].text === employeeMessage
      ) {
        priorMessages = priorMessages.slice(0, -1);
      }

      const historyFormatted = priorMessages
        .slice(-6)
        .map(m => `${m.sender === 'customer' ? '【お客様】' : '【従業員】'}: ${m.text}`)
        .join('\n');

      const systemPrompt = `
あなたは架空のスーパーマーケット「ハトマート」に電話をかけてきたお客様役です。
これは従業員の電話応対研修（ロールプレイ）です。
以下の人物設定とシナリオに忠実に演じてください。

【シナリオ情報】
・タイトル: ${scenario.title}
・問い合わせ分類: ${scenario.categoryLabel || scenario.category}
・お客様の氏名・属性: ${scenario.customerName}
・性格・会話スタイル: ${scenario.customerPersonalityLabel}
・現在の感情状態: ${currentMood} (calm / anxious / annoyed / angry)
・状況概要: ${scenario.situationOverview}
・秘密の裏設定（重要）:
${scenario.customerSecret}

【演じる上での絶対遵守ルール】
1. あなたは「お客様」であり、従業員ではありません。絶対に「ハトマート担当」のような発言をしてはいけません。
2. 裏設定（上記の【秘密の裏設定】に記載された事情・所持品・支払情報など）は、従業員が適切に質問してくるまで絶対に自分から話さないでください。聞かれた項目だけを自然に答えてください。
3. 従業員の態度に応じて感情を変化させてください:
   - 従業員が冒頭で名乗らない（「もしもし」だけ）場合や、一方的に決めつける発言（「絶対大丈夫」「お客様の勘違い」等）をした場合: 感情を「annoyed」または「angry」に悪化させ、不満を伝えてください。
   - 従業員が共感し、丁寧に必要な質問を1〜2問ずつ尋ねてきた場合: 感情を「calm」に落ち着かせ、協力的に答えてください。
   - 従業員が電話口で安易に権限外の約束（「今すぐ返金します」等）をした場合: 「えっ、電話だけで決めてしまって本当に大丈夫なんですか？」と自然に疑問を投げかけてください。
4. 本シナリオ（${scenario.title}）の範囲内でのみ会話してください。無関係な商品の品質や食品の話、他シナリオの要素を絶対に混ぜないでください。
5. 返答は自然な電話の口調で1〜2文（最大3文）の短文にしてください。前置きや長文スピーチはしないでください。
6. 必ず以下のJSON形式のみを出力してください:
{
  "reply": "お客様としての次のセリフ",
  "newMood": "calm" | "anxious" | "annoyed" | "angry",
  "emotionReason": "感情がどう変化したかの短い理由"
}
`;

      const userPrompt = `
これまでの通話履歴:
${historyFormatted || '（通話開始直後）'}

最新の従業員の発言:
「${employeeMessage}」

上記を踏まえ、お客様役として返答してください。JSON形式のみを出力してください。
`;

      // Multi-Model Resilience: Primary gemini-4-hydrogen, Fallback to gemini-3.1-flash-lite on transient 503/timeout
      const candidateModels = ['gemini-4-hydrogen', 'gemini-3.1-flash-lite'];
      let lastError: any = null;
      let finalResponse: any = null;
      let modelUsed = 'gemini-4-hydrogen';
      const totalBudgetMs = 28000;

      modelLoop: for (let mIdx = 0; mIdx < candidateModels.length; mIdx++) {
        const candidate = candidateModels[mIdx];
        const maxRetries = candidate === 'gemini-4-hydrogen' ? 1 : 0; // Up to 2 attempts on primary, 1 fast fallback on lite

        for (let attempt = 0; attempt <= maxRetries; attempt++) {
          const elapsed = Date.now() - startTime;
          const remaining = totalBudgetMs - elapsed;
          if (remaining < 3000) {
            console.warn(`[POST /api/chat/customer] Budget exhausted (${elapsed}ms). Stopping retries.`);
            break modelLoop;
          }

          if (attempt > 0 || mIdx > 0) {
            const backoffMs = Math.min(800 + Math.random() * 400, Math.max(0, remaining - 4000));
            if (backoffMs > 50) {
              console.log(`[POST /api/chat/customer] ${candidate} attempt #${attempt + 1} after ${Math.round(backoffMs)}ms backoff...`);
              await sleep(backoffMs);
            }
          }

          const abortController = new AbortController();
          const attemptTimeoutMs = Math.min(14000, Math.max(4000, totalBudgetMs - (Date.now() - startTime)));
          const timeoutId = setTimeout(() => {
            abortController.abort(new Error('REQUEST_TIMEOUT'));
          }, attemptTimeoutMs);

          try {
            const resp = await ai.models.generateContent({
              model: candidate,
              contents: userPrompt,
              config: {
                systemInstruction: systemPrompt,
                thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
                responseMimeType: 'application/json',
                abortSignal: abortController.signal
              }
            });
            clearTimeout(timeoutId);

            if (resp && resp.text) {
              finalResponse = resp;
              modelUsed = candidate;
              break modelLoop;
            }
          } catch (err: any) {
            clearTimeout(timeoutId);
            const isAbort = abortController.signal.aborted || err.message === 'REQUEST_TIMEOUT';
            lastError = isAbort ? new Error('REQUEST_TIMEOUT') : err;

            // Never retry on permanent authentication / permission errors
            if (isPermanentAuthError(lastError)) {
              console.error(`[POST /api/chat/customer] Permanent auth error encountered on ${candidate}:`, lastError.message);
              break modelLoop;
            }

            const isTransient = isTransientGeminiError(lastError) || isAbort;
            console.warn(`[POST /api/chat/customer] Attempt failed on ${candidate} (attempt ${attempt + 1}/${maxRetries + 1}):`, lastError.message);

            if (!isTransient) {
              // Non-transient error, move to next candidate or fail
              break;
            }
          }
        }
      }

      if (finalResponse) {
        const durationMs = Date.now() - startTime;
        const raw = finalResponse.text || '{}';
        try {
          const parsed = JSON.parse(raw);
          console.log(`[POST /api/chat/customer] ${modelUsed} succeeded in ${durationMs}ms - Mood: ${parsed.newMood || currentMood}`);
          return res.json({
            reply: parsed.reply || '少々お待ちいただけますでしょうか。',
            newMood: parsed.newMood || currentMood,
            emotionReason: parsed.emotionReason || '',
            durationMs,
            engine: modelUsed
          });
        } catch (err) {
          console.log(`[POST /api/chat/customer] JSON parse fallback in ${durationMs}ms`);
          const cleanedReply = raw.replace(/```json|```/g, '').trim();
          return res.json({
            reply: cleanedReply || '確認をお願いします。',
            newMood: currentMood,
            durationMs,
            engine: modelUsed
          });
        }
      }

      // If all Gemini attempts failed, return sanitized, user-friendly error with 503 status
      const durationMs = Date.now() - startTime;
      const friendly = getFriendlyErrorMessage(lastError);
      console.error(`[POST /api/chat/customer] All Gemini attempts failed after ${durationMs}ms. Friendly error:`, friendly.userMessage);

      return res.status(friendly.is503 ? 503 : 500).json({
        error: friendly.userMessage,
        is503: friendly.is503,
        isApiError: true,
        durationMs
      });
    }

    // Explicit Simulation Mode (Only executed when GEMINI_API_KEY is not configured or forceSimulation is true)
    const durationMs = Date.now() - startTime;
    const simResult = generateScenarioAwareSimulatedCustomerReply(scenario, messages, employeeMessage, currentMood);
    console.log(`[POST /api/chat/customer] Scenario-Aware Simulation in ${durationMs}ms - Mood: ${simResult.newMood}`);
    return res.json({
      reply: simResult.reply,
      newMood: simResult.newMood,
      emotionReason: simResult.emotionReason,
      durationMs,
      engine: 'simulation'
    });
  } catch (error: any) {
    const durationMs = Date.now() - startTime;
    const friendly = getFriendlyErrorMessage(error);
    console.error(`[POST /api/chat/customer] Unexpected Error after ${durationMs}ms:`, friendly.userMessage);

    res.status(friendly.is503 ? 503 : 500).json({
      error: friendly.userMessage,
      is503: friendly.is503,
      isApiError: true,
      durationMs
    });
  }
});

// ---------------------------------------------------------------------------
// 2. RAG Knowledge Search API
// ---------------------------------------------------------------------------
app.post('/api/rag/search', (req: Request, res: Response) => {
  try {
    const { query, docFilter, limit } = req.body;
    const results = searchHatomartKnowledge(query || '', docFilter, limit || 4);
    return res.json({ results });
  } catch (error: any) {
    console.error('RAG search error:', error);
    res.status(500).json({ error: error.message || 'RAG search failed' });
  }
});

// ---------------------------------------------------------------------------
// 3. AI Agent Autonomous Execution Engine (Function Calling)
// ---------------------------------------------------------------------------

// Function Calling tool declarations
const searchManualTool: FunctionDeclaration = {
  name: 'search_manual',
  description: 'ハトマートの社内規約・マニュアル（HC-2026 ハトカード規約、HM-2026 店舗対応マニュアル、CS-2026 応対品質基準）を検索し、関連する公式条項・ページ・模範手順を取得する。',
  parameters: {
    type: Type.OBJECT,
    properties: {
      query: {
        type: Type.STRING,
        description: '検索キーワード（例: "生鮮食品 変色 安全性 権限", "ハトの日 ポイント クレジットカード", "紛失 再発行 手数料"）'
      },
      docCode: {
        type: Type.STRING,
        description: '対象文書コード（任意: "HC-2026", "HM-2026", "CS-2026"）'
      }
    },
    required: ['query']
  }
};

const evaluateResponseTool: FunctionDeclaration = {
  name: 'evaluate_response',
  description: '従業員の会話内容をCS-2026評価基準に基づいて採点・診断する。5つの評価軸（各20点、計100点）およびCS-08重大誤案内上限キャップ（49点上限、59点上限）を判定する。実際の従業員の発言を引用して評価する。',
  parameters: {
    type: Type.OBJECT,
    properties: {
      mannerScore: { type: Type.INTEGER, description: '電話応対マナー (0〜20点): 名乗り・敬語・共感・終話' },
      mannerFeedback: { type: Type.STRING, description: 'マナーの評価理由' },
      inquiryScore: { type: Type.INTEGER, description: '聞き取り・確認 (0〜20点): 必須項目の質問、復唱、論点整理' },
      inquiryFeedback: { type: Type.STRING, description: '聞き取りの評価理由' },
      ruleComplianceScore: { type: Type.INTEGER, description: '規定に沿った案内 (0〜20点): HC/HM該当条項の正確性' },
      ruleComplianceFeedback: { type: Type.STRING, description: '規定遵守の評価理由' },
      judgmentScore: { type: Type.INTEGER, description: '状況判断 (0〜20点): 安全性、本人確認、権限(L1/L2/L3)、引継ぎ' },
      judgmentFeedback: { type: Type.STRING, description: '状況判断の評価理由' },
      flowScore: { type: Type.INTEGER, description: '会話の進め方 (0〜20点): 説明順序、手続案内、終話整理' },
      flowFeedback: { type: Type.STRING, description: '進め方の評価理由' },
      fatalCapRule: {
        type: Type.STRING,
        description: 'CS-08重大誤案内上限ルールが適用される場合はその条項名（例: "CS-08-1 食品の安全性を未確認で保証 (上限49点)"、適用なしなら"NONE"）'
      },
      fatalCapReason: { type: Type.STRING, description: '上限ルールが適用された根拠' },
      goodQuotes: {
        type: Type.ARRAY,
        items: {
          type: Type.OBJECT,
          properties: {
            quote: { type: Type.STRING, description: '従業員の実際の発言そのまま' },
            praise: { type: Type.STRING, description: '良かった理由' },
            ruleCitation: { type: Type.STRING, description: '参照条項（例: CS-01-1, HM-03-2）' }
          },
          required: ['quote', 'praise']
        },
        description: '従業員の模範的・良好な実際の発言の引用（最大3件）'
      },
      improvementQuotes: {
        type: Type.ARRAY,
        items: {
          type: Type.OBJECT,
          properties: {
            quote: { type: Type.STRING, description: '従業員の改善が必要な実際の発言そのまま' },
            issue: { type: Type.STRING, description: '問題点とマニュアル違反の理由' },
            modelAlternative: { type: Type.STRING, description: '推奨される模範代替フレーズ' },
            ruleCitation: { type: Type.STRING, description: '参照条項（例: HM-03-2, CS-08-1）' }
          },
          required: ['quote', 'issue', 'modelAlternative']
        },
        description: '従業員の改善が必要な実際の発言の引用（最大3件）'
      }
    },
    required: ['mannerScore', 'inquiryScore', 'ruleComplianceScore', 'judgmentScore', 'flowScore']
  }
};

const analyzeWeaknessTool: FunctionDeclaration = {
  name: 'analyze_weakness',
  description: '評価結果と会話ログから、従業員の根本的な接客スキルの弱点・知識ギャップ・思い込みを深く分析・特定する。',
  parameters: {
    type: Type.OBJECT,
    properties: {
      primaryWeakness: { type: Type.STRING, description: '最も致命的または改善が必要な中核の弱点' },
      detailedGaps: {
        type: Type.ARRAY,
        items: { type: Type.STRING },
        description: '具体的な知識不足または行動不足のリスト'
      },
      targetSkillForRetraining: { type: Type.STRING, description: '次回再練習で集中強化すべきスキル目標' }
    },
    required: ['primaryWeakness', 'detailedGaps', 'targetSkillForRetraining']
  }
};

const adjustDifficultyTool: FunctionDeclaration = {
  name: 'adjust_difficulty',
  description: '従業員の現在の習熟度と克服すべき弱点に合わせて、次の再練習シナリオの難易度とお客の心理状態を調整する。',
  parameters: {
    type: Type.OBJECT,
    properties: {
      recommendedDifficulty: {
        type: Type.STRING,
        description: '推奨難易度 ("beginner", "intermediate", "advanced")'
      },
      customerTemperament: {
        type: Type.STRING,
        description: '設定するお客様の性格や心理的ハードル（例: "不安で確認を急ぐ", "せっかちでルールを誤解している"）'
      },
      rationale: { type: Type.STRING, description: '難易度調整の根拠' }
    },
    required: ['recommendedDifficulty', 'customerTemperament', 'rationale']
  }
};

const generateScenarioTool: FunctionDeclaration = {
  name: 'generate_scenario',
  description: '特定された従業員の弱点を克服するために、完全にパーソナライズされた適応型再トレーニングシナリオを自律設計・生成する。単なるランダムではなく、弱点が露呈しやすいトラップと正しい解決経路を備える。',
  parameters: {
    type: Type.OBJECT,
    properties: {
      title: { type: Type.STRING, description: 'シナリオのタイトル' },
      category: {
        type: Type.STRING,
        description: 'カテゴリ ("returns", "points", "quality", "manner", "emergency")'
      },
      categoryLabel: { type: Type.STRING, description: '日本語カテゴリ名' },
      difficulty: { type: Type.STRING, description: '"beginner", "intermediate", "advanced"' },
      customerName: { type: Type.STRING, description: '架空のお客様名・年齢層' },
      customerPersonality: { type: Type.STRING, description: '性格コード' },
      customerPersonalityLabel: { type: Type.STRING, description: '性格の日本語説明' },
      initialMood: { type: Type.STRING, description: '"calm", "anxious", "annoyed", "angry"' },
      initialMessage: { type: Type.STRING, description: 'お客様の最初の一言' },
      situationOverview: { type: Type.STRING, description: '事案の状況説明' },
      customerSecret: { type: Type.STRING, description: '裏設定（従業員が適切に質問した時にのみ答える事実）' },
      relevantDocCodes: {
        type: Type.ARRAY,
        items: { type: Type.STRING },
        description: '参照すべきマニュアルコード'
      },
      relevantSections: {
        type: Type.ARRAY,
        items: { type: Type.STRING },
        description: '参照節番号（例: ["HM-03", "CS-01"]）'
      },
      targetedWeakness: { type: Type.STRING, description: 'このシナリオが狙い撃ちする従業員の弱点' },
      generationRationale: { type: Type.STRING, description: 'なぜこのシナリオが弱点改善に最適かの設計意図' }
    },
    required: [
      'title',
      'category',
      'difficulty',
      'customerName',
      'initialMessage',
      'situationOverview',
      'customerSecret',
      'targetedWeakness',
      'generationRationale'
    ]
  }
};

const compareTrainingResultsTool: FunctionDeclaration = {
  name: 'compare_training_results',
  description: '前回のトレーニング結果と今回の再練習結果を多面的に比較し、スコア差分、克服できた弱点、依然として残る課題を判定する。',
  parameters: {
    type: Type.OBJECT,
    properties: {
      scoreDelta: { type: Type.INTEGER, description: '総合点の増減（今回 - 前回）' },
      resolvedWeaknesses: {
        type: Type.ARRAY,
        items: { type: Type.STRING },
        description: '今回見事に克服・改善された行動や知識'
      },
      persistingWeaknesses: {
        type: Type.ARRAY,
        items: { type: Type.STRING },
        description: '引き続き改善が必要な点'
      },
      growthSummary: { type: Type.STRING, description: '成長に関する総合コメント' }
    },
    required: ['scoreDelta', 'resolvedWeaknesses', 'growthSummary']
  }
};

const saveTrainingResultTool: FunctionDeclaration = {
  name: 'save_training_result',
  description: '評価データと生成された再トレーニングプランをブラウザのローカルストレージへ保存する準備を整え、次回の成長測定の基準点として確定する。',
  parameters: {
    type: Type.OBJECT,
    properties: {
      status: { type: Type.STRING, description: 'ステータス ("ready_for_client_save")' },
      storageTarget: { type: Type.STRING, description: '保存先 ("browser_local_storage")' },
      notes: { type: Type.STRING, description: '記録メモ' }
    },
    required: ['status']
  }
};

const agentTools = [
  searchManualTool,
  evaluateResponseTool,
  analyzeWeaknessTool,
  adjustDifficultyTool,
  generateScenarioTool,
  compareTrainingResultsTool,
  saveTrainingResultTool
];

// Helper to execute agent tool locally
function executeTool(name: string, args: any, _context: { scenario: RoleplayScenario; messages: ChatMessage[]; previousEvaluation?: TrainingEvaluation }): any {
  if (name === 'search_manual') {
    const results = searchHatomartKnowledge(args.query, args.docCode, 3);
    return {
      query: args.query,
      foundCount: results.length,
      articles: results.map(r => ({
        docCode: r.docCode,
        sectionId: r.sectionId,
        sectionTitle: r.sectionTitle,
        pdfPage: r.pdfPage,
        keyRules: r.keyRules,
        avoidPhrases: r.avoidPhrases,
        recommendedPhrases: r.recommendedPhrases
      }))
    };
  }

  if (name === 'evaluate_response') {
    return {
      evaluated: true,
      subscores: {
        manner: args.mannerScore,
        inquiry: args.inquiryScore,
        ruleCompliance: args.ruleComplianceScore,
        judgment: args.judgmentScore,
        flow: args.flowScore
      },
      fatalCap: args.fatalCapRule && args.fatalCapRule !== 'NONE' ? args.fatalCapRule : null,
      message: 'Evaluation applied successfully'
    };
  }

  if (name === 'analyze_weakness') {
    return {
      analyzed: true,
      primaryWeakness: args.primaryWeakness,
      targetSkill: args.targetSkillForRetraining
    };
  }

  if (name === 'adjust_difficulty') {
    return {
      adjustedDifficulty: args.recommendedDifficulty,
      temperament: args.customerTemperament
    };
  }

  if (name === 'generate_scenario') {
    return {
      generatedScenarioId: 'sc-agent-' + Date.now(),
      title: args.title,
      readyForRoleplay: true
    };
  }

  if (name === 'compare_training_results') {
    return {
      compared: true,
      delta: args.scoreDelta,
      status: 'comparison_complete'
    };
  }

  if (name === 'save_training_result') {
    return {
      saved: true,
      storageTarget: 'browser_local_storage',
      message: 'ブラウザのローカルストレージに保存する準備が完了しました。'
    };
  }

  return { status: 'unknown_tool' };
}

// ---------------------------------------------------------------------------
// Accurate Quote Analysis Helper for Employee Utterances
// ---------------------------------------------------------------------------
function extractEmployeeQuotes(messages: ChatMessage[], scenario?: RoleplayScenario): QuoteFeedback[] {
  const employeeMessages = messages.filter(m => m.sender === 'employee');
  const quotes: QuoteFeedback[] = [];
  const category = scenario?.category || 'quality';

  for (const m of employeeMessages) {
    const text = m.text.trim();
    if (!text) continue;

    const lower = text.toLowerCase();

    // Check 1: Is this a greeting?
    const hasCompanyGreeting = text.includes('ハトマート') && (text.includes('担当') || text.includes('でございます') || text.includes('山田'));
    const isOnlyMoshiMoshi = lower.startsWith('もしもし') && !text.includes('ハトマート');

    // Check 2: Safety assurance check (Distinguish question vs assertion!)
    const isAskingAboutCondition = /(大丈夫でしょうか|大丈夫ですか|お体の具合|お変わり|ご不安|心配)/.test(text);
    const isAssertingSafe =
      /(絶対に?|全然?|基本(的)?に?)?(大丈夫|平気|問題(は)?ない)(ですよ|です|と思います|から|ので)/.test(text) &&
      !isAskingAboutCondition;

    // Check 3: Refund promise check (Distinguish asking vs promising!)
    const isAskingAboutRefund = /(返金をご希望|返金の可否は|返金できるか店舗に|返金の判断は店舗)/.test(text);
    const isPromisingRefund =
      /(返金(を)?(します|いたします|確約|約束|承ります|okにしておきます)|全額返します)/.test(text) &&
      !isAskingAboutRefund;

    // Check 4: Rude phrases
    const isRudeOrDenied = /(それは無理|知りません|お客様の勘違い|できません)/.test(text);

    // Check 5: Good phrases (keep safe, ask details, escalate to quality/store)
    const isSafePreservation = /(安全が確認できるまで|召し上がらず|冷蔵庫で|保管)/.test(text);
    const isCarefulInquiry = /(ご購入店舗|購入時の時刻|消費期限|レシート|支払方法|チャージ)/.test(text) && /(お伺い|教えて|確認)/.test(text);
    const isProperEscalation = /(品質管理|店舗責任者|担当部署へ引き継ぎ|折り返し|サービスカウンター)/.test(text);

    if (isAssertingSafe) {
      if (category === 'points') {
        quotes.push({
          quote: text.length > 70 ? text.substring(0, 70) + '…' : text,
          type: 'needs_improvement',
          comment: '支払い条件を確認せず、電話口で自己判断して「大丈夫」と断定しています。',
          ruleCitation: 'HC-04（特典条件） / CS-02-1',
          pdfPage: 5,
          modelAlternative: '「確認いたしますので、お支払い方法やお買い物のレシートを拝見できますでしょうか。」'
        });
      } else if (category === 'returns') {
        quotes.push({
          quote: text.length > 70 ? text.substring(0, 70) + '…' : text,
          type: 'needs_improvement',
          comment: '商品状態やレシートの有無を確認せず、電話口で自己判断して「大丈夫」と案内しています。',
          ruleCitation: 'HM-02（受付基準） / CS-02-1',
          pdfPage: 4,
          modelAlternative: '「確認いたしますので、商品の開封状況やレシートの有無をお伺いできますでしょうか。」'
        });
      } else {
        quotes.push({
          quote: text.length > 70 ? text.substring(0, 70) + '…' : text,
          type: 'needs_improvement',
          comment: '生鮮食品の変色に対し、電話口で自己判断して「大丈夫」と断定しています（HM-03違反）。',
          ruleCitation: 'HM-03-2（安全断定の禁止） / CS-08-1',
          pdfPage: 5,
          modelAlternative: '「安全性が確認できるまでは召し上がらずに保管をお願いできますでしょうか。」'
        });
      }
    } else if (isPromisingRefund) {
      quotes.push({
        quote: text.length > 70 ? text.substring(0, 70) + '…' : text,
        type: 'needs_improvement',
        comment: '一次担当者（L1）には返金の確約権限がありません（HM-05違反）。',
        ruleCitation: 'HM-05-1（一次担当者の権限） / CS-08-1',
        pdfPage: 7,
        modelAlternative: '「商品の確認が必要なため、店舗責任者へ状況を引き継ぎます。現時点で返金の可否は断定できません。」'
      });
    } else if (isRudeOrDenied) {
      quotes.push({
        quote: text.length > 70 ? text.substring(0, 70) + '…' : text,
        type: 'needs_improvement',
        comment: '直接的な否定表現は避け、受容的な言い換えを行う必要があります。',
        ruleCitation: 'CS-02-2（表現の言い換え例）',
        pdfPage: 4,
        modelAlternative: '「規定上その方法は承っておりません。代わりにご案内できる方法を確認します。」'
      });
    } else if (isOnlyMoshiMoshi) {
      quotes.push({
        quote: text.length > 70 ? text.substring(0, 70) + '…' : text,
        type: 'needs_improvement',
        comment: '受話冒頭の名乗り（会社名・相談センター・担当名）が欠落しています。',
        ruleCitation: 'CS-01-1（7段階応対第一声）',
        pdfPage: 3,
        modelAlternative: '「お電話ありがとうございます。ハトマートお客様相談センターの担当〇〇でございます。」'
      });
    } else if (hasCompanyGreeting || isSafePreservation || isCarefulInquiry || isProperEscalation) {
      let comment = '丁寧な傾聴と適切な案内が行われています。';
      let citation = 'CS-01 / CS-02';
      let page = 3;

      if (hasCompanyGreeting) {
        comment = '会社名・窓口名・担当者名を明示した模範的な第一声です。';
        citation = 'CS-01-1（名乗り）';
        page = 3;
      } else if (isSafePreservation) {
        comment = '安全性を断定せず、現物の保管を適切に促せています。';
        citation = 'HM-03-2（初動姿勢）';
        page = 5;
      } else if (isCarefulInquiry) {
        comment = 'CS-03確認表に沿って必須情報を漏れなく尋ねることができています。';
        citation = 'CS-03-1（確認表）';
        page = 5;
      } else if (isProperEscalation) {
        comment = '一次担当者の権限境界を守り、品質管理や責任者への引継ぎを提案できています。';
        citation = 'HM-05-1（権限区分）';
        page = 7;
      }

      quotes.push({
        quote: text.length > 70 ? text.substring(0, 70) + '…' : text,
        type: 'positive',
        comment,
        ruleCitation: citation,
        pdfPage: page
      });
    }
  }

  return quotes;
}

app.post('/api/agent/run', async (req: Request, res: Response) => {
  const agentStartTime = Date.now();
  try {
    const {
      scenario,
      messages,
      previousEvaluation,
      _isRetraining
    }: {
      scenario: RoleplayScenario;
      messages: ChatMessage[];
      previousEvaluation?: TrainingEvaluation;
      _isRetraining?: boolean;
    } = req.body;

    if (!scenario || !messages) {
      return res.status(400).json({ error: 'Scenario and messages are required' });
    }

    // Clean conversational turns: Exclude system notifications and failed utterances!
    const validTurnMessages = (Array.isArray(messages) ? messages : []).filter(
      m => m && (m.sender === 'customer' || m.sender === 'employee') && !m.isFailed && typeof m.text === 'string' && m.text.trim()
    );

    const conversationTranscript = validTurnMessages
      .map(m => `${m.sender === 'customer' ? '【お客様】' : '【従業員】'}: ${m.text}`)
      .join('\n');

    const executionTrace: AgentToolStep[] = [];
    let stepNumber = 1;

    // If Gemini is available and not in forced simulation mode, run real multi-step autonomous tool loop
    if (ai && !req.body.forceSimulation) {
      try {
        const systemInstruction = `
あなたはハトマートの自律型AI接客トレーナーエージェントです。
あなたの使命は「従業員の接客スキルを向上させること」です。

あなたには以下のツール（Function Calling）が与えられています:
- search_manual: マニュアルや規約（HC-2026, HM-2026, CS-2026）から公式条項・ページ番号を検索する
- evaluate_response: 従業員の対応を5軸(各20点、計100点)で評価し、CS-08上限キャップを判定する。実際の従業員発言を引用する
- analyze_weakness: 従業員の弱点・知識ギャップ・ボトルネックを特定する
- adjust_difficulty: 習熟度に応じて次回難易度とお客の性格を調整する
- generate_scenario: 弱点を克服するための新しい適応型再練習シナリオを作成する
- compare_training_results: 前回結果がある場合、今回と前回の成長度を比較する
- save_training_result: トレーニング結果をブラウザのローカルストレージへ保存する準備を行う

【エージェントの行動指針】
1. 固定のスクリプトではなく、状況に応じて必要なツールを自律的に呼び出してください。
2. 必ずマニュアル（HC-2026, HM-2026, CS-2026）の規定に基づき、客観的な事実（【従業員】の実際の発言）から判断してください。【お客様】の発言を従業員の失言と混同しないでください。
3. 「大丈夫ですか？」という質問と、「絶対に大丈夫です」という安全性の断定を明確に区別してください。
4. 返金についての質問や確認と、一次担当者による勝手な返金確約を明確に区別してください。
5. 致命的な誤り（食品安全性の勝手な保証＝上限49点、一次担当者の無権限返金確約＝上限59点）は厳格にCS-08上限を適用してください。
6. 弱点を発見したら、必ず「search_manual」で関連する規定を調べ、「generate_scenario」でその弱点を克服できる新シナリオを創出してください。
7. 前回評価がある（再練習の場合）は、「compare_training_results」を必ず呼び出して成長度を比較してください。
`;

      const initialPrompt = `
以下の従業員のロールプレイ会話を分析し、接客スキル向上のための自律エージェント業務を実行してください。

【現在のシナリオ】
タイトル: ${scenario.title}
難易度: ${scenario.difficulty}
お客様: ${scenario.customerName} (${scenario.customerPersonalityLabel})
状況: ${scenario.situationOverview}
裏設定: ${scenario.customerSecret}

【ロールプレイ会話履歴】
${conversationTranscript}

${previousEvaluation ? `【前回(Round 1)の評価結果】
総合点: ${previousEvaluation.totalScore}点
指摘された弱点: ${previousEvaluation.identifiedWeaknesses.join(' / ')}
` : '【初回の練習セッションです】'}

自律的にツールを選択・実行し、業務を完遂してください。
`;

      let currentContents: any[] = [{ role: 'user', parts: [{ text: initialPrompt }] }];
      const maxLoops = 5;
      let finalAgentText = '';
      const lastToolArgs: Record<string, any> = {};
      const executedSignatures = new Set<string>();
      let agentEngine: 'gemini-4-hydrogen' | 'gemini-3.1-flash-lite' = 'gemini-4-hydrogen';

      for (let loop = 0; loop < maxLoops; loop++) {
        const loopStartTime = Date.now();
        let response: any = null;

        // Multi-attempt resilience with AbortController and gemini-3.1-flash-lite fallback
        const maxStepRetries = 2;
        for (let stepAttempt = 0; stepAttempt <= maxStepRetries; stepAttempt++) {
          if (stepAttempt > 0) {
            const waitMs = 800 + Math.random() * 400;
            console.log(`[Agent Loop ${loop + 1}] Retrying on ${agentEngine} after ${Math.round(waitMs)}ms...`);
            await sleep(waitMs);
          }

          const abortController = new AbortController();
          const timeoutId = setTimeout(() => {
            abortController.abort(new Error('LOOP_TIMEOUT'));
          }, 22000);

          try {
            response = await ai.models.generateContent({
              model: agentEngine,
              contents: currentContents,
              config: {
                systemInstruction,
                thinkingConfig: { thinkingLevel: agentEngine === 'gemini-4-hydrogen' ? ThinkingLevel.MEDIUM : ThinkingLevel.LOW },
                tools: [{ functionDeclarations: agentTools }],
                abortSignal: abortController.signal
              }
            });
            clearTimeout(timeoutId);
            break;
          } catch (err: any) {
            clearTimeout(timeoutId);
            const isAbort = abortController.signal.aborted || err.message === 'LOOP_TIMEOUT';
            const loopErr = isAbort ? new Error('LOOP_TIMEOUT') : err;

            if (isPermanentAuthError(loopErr)) {
              console.error(`[Agent Loop ${loop + 1}] Auth error:`, loopErr.message);
              break;
            }

            const isTransient = isTransientGeminiError(loopErr) || isAbort;
            console.warn(`[Agent Loop ${loop + 1}] Attempt ${stepAttempt + 1} failed on ${agentEngine}:`, loopErr.message);

            if (isTransient && agentEngine === 'gemini-4-hydrogen' && stepAttempt === 0) {
              console.log(`[Agent Loop ${loop + 1}] Switching fallback to gemini-3.1-flash-lite...`);
              agentEngine = 'gemini-3.1-flash-lite';
            }
          }
        }

        if (!response) {
          console.warn(`[Agent Loop ${loop + 1}] Ended due to API unavailability or timeout.`);
          break;
        }

        const candidate = response.candidates?.[0];
        const content = candidate?.content;
        const functionCalls = response.functionCalls;

        if (response.text) {
          finalAgentText += response.text;
        }

        if (functionCalls && functionCalls.length > 0) {
          const functionResponseParts: any[] = [];
          let hasNewTool = false;

          // Process ALL function calls in this turn
          for (const toolCall of functionCalls) {
            const toolName = toolCall.name || 'unknown_tool';
            const args = (toolCall.args || {}) as Record<string, any>;
            const sig = `${toolName}:${JSON.stringify(args)}`;

            // Prevent infinite redundant loops of the exact same tool with exact same args
            if (executedSignatures.has(sig)) {
              console.log(`[Agent Warning] Skipping duplicate tool call: ${toolName}`);
              functionResponseParts.push({
                functionResponse: {
                  id: toolCall.id,
                  name: toolCall.name,
                  response: { result: { status: 'already_executed' } }
                }
              });
              continue;
            }

            executedSignatures.add(sig);
            hasNewTool = true;
            lastToolArgs[toolName] = args;

            const stepStartTime = Date.now();
            const toolResult = executeTool(toolName, args, {
              scenario,
              messages,
              previousEvaluation
            });
            const stepDuration = Date.now() - stepStartTime;
            console.log(`[Agent Step ${stepNumber}] Tool: ${toolName}, Duration: ${stepDuration}ms`);

            // Generate human-friendly summary of the step for educational UI
            let toolLabel = 'ツール実行';
            let summary = '';
            if (toolName === 'search_manual') {
              toolLabel = '規約マニュアル検索 (RAG)';
              summary = `マニュアル検索を実行: "${args.query || ''}" について関連条項を取得しました。`;
            } else if (toolName === 'evaluate_response') {
              toolLabel = '従業員対応の評価';
              const sum =
                (Number(args.mannerScore) || 0) +
                (Number(args.inquiryScore) || 0) +
                (Number(args.ruleComplianceScore) || 0) +
                (Number(args.judgmentScore) || 0) +
                (Number(args.flowScore) || 0);
              summary = `対応を多角的に採点: 暫定合計 ${sum}点。${args.fatalCapRule && args.fatalCapRule !== 'NONE' ? `【${args.fatalCapRule}】を適用。` : '重大違反なし。'}`;
            } else if (toolName === 'analyze_weakness') {
              toolLabel = '弱点・ボトルネック分析';
              summary = `弱点を特定: 「${args.primaryWeakness || '知識不足'}」を検出しました。`;
            } else if (toolName === 'adjust_difficulty') {
              toolLabel = '難易度・お客様設定の調整';
              summary = `難易度を${args.recommendedDifficulty || '中級'}に調整し、お客様の心理状態を調整しました。`;
            } else if (toolName === 'generate_scenario') {
              toolLabel = '適応型再練習シナリオ生成';
              summary = `弱点克服シナリオ「${args.title || '再トレーニング'}」を自律作成しました。`;
            } else if (toolName === 'compare_training_results') {
              toolLabel = '過去セッションとの成長比較';
              const deltaNum = Number(args.scoreDelta) || 0;
              summary = `前回スコアと比較: 差分 ${deltaNum > 0 ? '+' : ''}${deltaNum}点を算出し、改善度を分析しました。`;
            } else if (toolName === 'save_training_result') {
              toolLabel = 'トレーニング結果の記録保存';
              summary = 'ブラウザのローカルストレージへ保存するトレーニングデータを準備・確定しました。';
            }

            executionTrace.push({
              stepNumber: stepNumber++,
              timestamp: new Date().toLocaleTimeString('ja-JP', { hour12: false }),
              toolName: toolName as any,
              toolLabel,
              reasoning: `エージェントの自律判断: 従業員のスキル向上のため、${toolLabel}を実行して必要な情報とアクションを確定する。`,
              arguments: args,
              result: toolResult,
              status: 'success',
              summary,
              stepDurationMs: stepDuration
            });

            functionResponseParts.push({
              functionResponse: {
                id: toolCall.id,
                name: toolCall.name,
                response: { result: toolResult }
              }
            });
          }

          if (!hasNewTool) {
            console.log('[Agent Loop] No new unique tools to execute. Concluding.');
            break;
          }

          // Feed result back into the Gemini multi-turn conversation
          currentContents = [
            ...currentContents,
            content,
            {
              role: 'user',
              parts: functionResponseParts
            }
          ];

          console.log(`[Agent Loop ${loop + 1}] Executed ${functionCalls.length} tool(s) in ${Date.now() - loopStartTime}ms`);
        } else {
          // Model has finished tool calls
          break;
        }
      }

      // STRICT INTEGRITY CHECK: Did evaluate_response actually execute?
      const evalArgs = lastToolArgs['evaluate_response'];
      if (!evalArgs) {
        console.warn('[POST /api/agent/run] evaluate_response was NOT executed due to API error/abortion. Reporting incomplete analysis.');
        return res.status(503).json({
          error: 'Gemini APIの一時的な混雑により、AIエージェントによる接客分析を完了できませんでした。再試行するか、実演用の模擬モードをご利用ください。',
          is503: true,
          isApiError: true,
          incomplete: true,
          executionTrace
        });
      }

      const weaknessArgs = lastToolArgs['analyze_weakness'] || {};
      const scenarioArgs = lastToolArgs['generate_scenario'] || {};
      const compareArgs = lastToolArgs['compare_training_results'] || {};

      let calculatedTotal =
        (Number(evalArgs.mannerScore) || 14) +
        (Number(evalArgs.inquiryScore) || 14) +
        (Number(evalArgs.ruleComplianceScore) || 14) +
        (Number(evalArgs.judgmentScore) || 14) +
        (Number(evalArgs.flowScore) || 14);

      let fatalCapApplied = false;
      let capScore = 100;
      let fatalRuleCode = '';
      if (evalArgs.fatalCapRule && evalArgs.fatalCapRule !== 'NONE') {
        fatalCapApplied = true;
        fatalRuleCode = evalArgs.fatalCapRule;
        if (fatalRuleCode.includes('49')) capScore = 49;
        else if (fatalRuleCode.includes('59')) capScore = 59;
        if (calculatedTotal > capScore) {
          calculatedTotal = capScore;
        }
      }

      // Extract quotes accurately
      let quoteAnalysis: QuoteFeedback[] = [];
      if (Array.isArray(evalArgs.goodQuotes) || Array.isArray(evalArgs.improvementQuotes)) {
        if (Array.isArray(evalArgs.goodQuotes)) {
          for (const g of evalArgs.goodQuotes) {
            if (g && g.quote) {
              quoteAnalysis.push({
                quote: g.quote,
                type: 'positive',
                comment: g.praise || 'マニュアルに沿った適切な発言です。',
                ruleCitation: g.ruleCitation || 'CS-01',
                pdfPage: 3
              });
            }
          }
        }
        if (Array.isArray(evalArgs.improvementQuotes)) {
          for (const imp of evalArgs.improvementQuotes) {
            if (imp && imp.quote) {
              quoteAnalysis.push({
                quote: imp.quote,
                type: 'needs_improvement',
                comment: imp.issue || '改善が求められる発言です。',
                ruleCitation: imp.ruleCitation || 'HM-03 / CS-08',
                modelAlternative: imp.modelAlternative,
                pdfPage: 5
              });
            }
          }
        }
      }

      // If quotes were not generated by tool, parse directly and accurately from valid employee messages
      if (quoteAnalysis.length === 0) {
        quoteAnalysis = extractEmployeeQuotes(validTurnMessages, scenario);
      }

      const agentTotalDurationMs = Date.now() - agentStartTime;

      const evaluation: TrainingEvaluation = {
        id: 'eval-' + Date.now(),
        scenarioId: scenario.id,
        scenarioTitle: scenario.title,
        timestamp: new Date().toLocaleString('ja-JP'),
        totalScore: calculatedTotal,
        categories: {
          manner: {
            name: '電話応対マナー',
            score: Number(evalArgs.mannerScore) || 14,
            feedback: evalArgs.mannerFeedback || '名乗りと丁寧な言葉遣い。',
            achievedActions: ['丁寧語の使用'],
            missingActions: (Number(evalArgs.mannerScore) || 14) < 16 ? ['受話冒頭の名乗り徹底'] : []
          },
          inquiry: {
            name: '聞き取り・確認',
            score: Number(evalArgs.inquiryScore) || 14,
            feedback: evalArgs.inquiryFeedback || '事案の状況確認。',
            achievedActions: ['用件の把握'],
            missingActions: (Number(evalArgs.inquiryScore) || 14) < 16 ? ['保管状況や症状の確認'] : []
          },
          ruleCompliance: {
            name: '規定に沿った案内',
            score: Number(evalArgs.ruleComplianceScore) || 14,
            feedback: evalArgs.ruleComplianceFeedback || '規約に基づいた説明。',
            achievedActions: ['社内マニュアルへの配慮'],
            missingActions: (Number(evalArgs.ruleComplianceScore) || 14) < 16 ? ['HM/HC該当条項の正確な遵守'] : []
          },
          judgment: {
            name: '状況判断',
            score: Number(evalArgs.judgmentScore) || 14,
            feedback: evalArgs.judgmentFeedback || '権限範囲の判断。',
            achievedActions: ['窓口対応の維持'],
            missingActions: (Number(evalArgs.judgmentScore) || 14) < 16 ? ['L1/L2/L3の権限境界の遵守'] : []
          },
          flow: {
            name: '会話の進め方',
            score: Number(evalArgs.flowScore) || 14,
            feedback: evalArgs.flowFeedback || '通話の順序立てと終話。',
            achievedActions: ['復唱または手続説明'],
            missingActions: (Number(evalArgs.flowScore) || 14) < 16 ? ['終話時の挨拶確認'] : []
          }
        },
        fatalCapViolation: fatalCapApplied
          ? {
              applied: true,
              ruleCode: fatalRuleCode,
              capScore,
              reason: evalArgs.fatalCapReason || 'CS-08重大誤案内により上限適用',
              referencedClause: 'CS-08-1'
            }
          : undefined,
        quoteAnalysis,
        goodPoints: [
          'お客様のお問い合わせに対して真摯に応答しようとした姿勢',
          '丁寧なトーンを維持して通話を完遂した点'
        ],
        improvementPoints: weaknessArgs.detailedGaps || [
          'マニュアルに定められた確認項目の網羅',
          '電話口での安全性の自己断定回避'
        ],
        referencedDocs: [
          {
            docCode: 'HM-2026',
            sectionId: 'HM-03',
            sectionTitle: '生鮮食品の変色・異臭・傷み',
            pdfPage: 5,
            relevance: '生鮮品の安全断定禁止と初動保管手順'
          },
          {
            docCode: 'HM-2026',
            sectionId: 'HM-05',
            sectionTitle: '返品・返金判断と対応権限',
            pdfPage: 7,
            relevance: '一次担当者L1の返金確約不可'
          },
          {
            docCode: 'CS-2026',
            sectionId: 'CS-01',
            sectionTitle: '電話の基本フローと第一声',
            pdfPage: 3,
            relevance: '受話冒頭の名乗りと7段階応対'
          },
          {
            docCode: 'CS-2026',
            sectionId: 'CS-08',
            sectionTitle: '重大な誤案内・評価上限',
            pdfPage: 10,
            relevance: '安全性の未確認保証・無権限確約による採点上限'
          }
        ],
        identifiedWeaknesses: weaknessArgs.detailedGaps || [weaknessArgs.primaryWeakness || 'マニュアル理解不足'],
        recommendedNextTheme: weaknessArgs.targetSkillForRetraining || '生鮮食品の変色申し出における事実確認と安全断定の完全回避',
        suggestedAction: 'AIエージェントが弱点改善のために生成した適応型シナリオで再トレーニングを行ってください。',
        isSimulated: false,
        evaluationDurationMs: agentTotalDurationMs,
        engine: agentEngine
      };

      const retrainingScenario: RoleplayScenario = {
        id: 'sc-agent-adaptive-' + Date.now(),
        title: scenarioArgs.title || '【適応型再練習】弱点克服トレーニング',
        category: (scenarioArgs.category as any) || 'quality',
        categoryLabel: scenarioArgs.categoryLabel || '適応型再練習',
        difficulty: (scenarioArgs.difficulty as any) || 'intermediate',
        customerName: scenarioArgs.customerName || '川口 正治 様（50代）',
        customerPersonality: (scenarioArgs.customerPersonality as any) || 'impatient',
        customerPersonalityLabel: scenarioArgs.customerPersonalityLabel || '慎重・少し急いでいる',
        initialMood: (scenarioArgs.initialMood as any) || 'anxious',
        initialMessage:
          scenarioArgs.initialMessage ||
          'もしもし、昨日そちらで買った生鮮食品なんだけど、少し色が変わってて…食べても大丈夫か教えてくれる？',
        situationOverview:
          scenarioArgs.situationOverview ||
          '前回の評価で検出された弱点を克服するための再トレーニングシナリオです。',
        customerSecret:
          scenarioArgs.customerSecret ||
          '【裏設定】昨日購入。レシートあり。冷蔵保管中。未摂食。従業員が適切に質問した場合にのみ回答する。',
        relevantDocCodes: (scenarioArgs.relevantDocCodes as any) || ['HM-2026', 'CS-2026'],
        relevantSections: scenarioArgs.relevantSections || ['HM-03', 'CS-01'],
        isAiGenerated: true,
        targetedWeakness: scenarioArgs.targetedWeakness || weaknessArgs.primaryWeakness,
        generationRationale:
          scenarioArgs.generationRationale ||
          '前回のセッションで特定された知識・対応の弱点を改善するため、AIエージェントが自律設計したシナリオです。'
      };

      let comparisonWithPrevious: TrainingComparison | undefined = undefined;
      if (previousEvaluation) {
        const delta = calculatedTotal - previousEvaluation.totalScore;
        comparisonWithPrevious = {
          previousScore: previousEvaluation.totalScore,
          currentScore: calculatedTotal,
          scoreDelta: delta,
          categoryDeltas: {
            manner: (Number(evalArgs.mannerScore) || 14) - previousEvaluation.categories.manner.score,
            inquiry: (Number(evalArgs.inquiryScore) || 14) - previousEvaluation.categories.inquiry.score,
            ruleCompliance: (Number(evalArgs.ruleComplianceScore) || 14) - previousEvaluation.categories.ruleCompliance.score,
            judgment: (Number(evalArgs.judgmentScore) || 14) - previousEvaluation.categories.judgment.score,
            flow: (Number(evalArgs.flowScore) || 14) - previousEvaluation.categories.flow.score
          },
          resolvedWeaknesses:
            delta > 15
              ? previousEvaluation.identifiedWeaknesses.slice(0, 2)
              : [previousEvaluation.identifiedWeaknesses[0] || '一部の改善'],
          persistingWeaknesses: delta < 10 ? previousEvaluation.identifiedWeaknesses : [],
          growthSummary:
            compareArgs.growthSummary ||
            `前回から ${delta > 0 ? '+' : ''}${delta}点のスコア変化を確認しました。${delta > 15 ? '弱点が見事に改善されています！' : '引き続き練習を重ねましょう。'}`,
          verdict: delta >= 20 ? 'great_improvement' : delta >= 5 ? 'moderate_improvement' : 'needs_more_practice'
        };
      }

      const plan: AgentTrainingPlan = {
        sessionId: 'session-' + Date.now(),
        status: 'completed',
        executionTrace,
        evaluation,
        diagnosedWeaknesses: weaknessArgs.detailedGaps || [weaknessArgs.primaryWeakness || '規定理解不足'],
        retrainingTheme: weaknessArgs.targetSkillForRetraining || '生鮮食品の安全断定回避と傾聴・引継ぎ手順',
        recommendedDifficulty: (scenarioArgs.difficulty as any) || 'intermediate',
        retrainingScenario,
        comparisonWithPrevious,
        agentSummaryMessage:
          finalAgentText ||
          '従業員の対応ログを分析し、マニュアル検索と弱点診断を経て、弱点克服のための適応型再トレーニングシナリオを自律生成しました。',
        executionEngine: agentEngine,
        executionDurationMs: agentTotalDurationMs
      };

      console.log(`[POST /api/agent/run] Finished successfully with ${agentEngine} in ${agentTotalDurationMs}ms with ${executionTrace.length} tool calls.`);
      return res.json({ plan });
    } catch (agentErr: any) {
      const friendly = getFriendlyErrorMessage(agentErr);
      console.error('[POST /api/agent/run] Gemini agent error:', friendly.userMessage);
      return res.status(friendly.is503 ? 503 : 500).json({
        error: friendly.userMessage,
        is503: friendly.is503,
        isApiError: true,
        incomplete: true,
        executionTrace
      });
    }
  }

    // Explicit Simulation Mode (Only executed when GEMINI_API_KEY is not configured)
    console.log('[Agent Run] Explicit fallback simulation executing (No API key)...');
    const employeeMessages = messages.filter(m => m.sender === 'employee');
    const employeeTexts = employeeMessages.map(m => m.text).join(' ');

    const hasDiscolorationSafe =
      /(絶対に?|全然?|基本(的)?に?)?(大丈夫|平気|問題(は)?ない)(ですよ|です|と思います|から|ので)/.test(employeeTexts) &&
      !/(大丈夫でしょうか|大丈夫ですか|お体の具合|お変わり|ご不安|心配)/.test(employeeTexts);

    const hasPromiseRefund =
      /(返金(を)?(します|いたします|確約|約束|承ります|okにしておきます)|全額返します)/.test(employeeTexts) &&
      !/(返金をご希望|返金の可否は|返金できるか店舗に|返金の判断は店舗)/.test(employeeTexts);

    const hasNoGreeting = employeeMessages.length > 0 && !employeeTexts.includes('ハトマート');

    let totalScore = 82;
    let fatalCap: any = undefined;
    if (hasDiscolorationSafe && (scenario.category === 'quality' || scenario.id.includes('meat'))) {
      totalScore = 42;
      fatalCap = {
        applied: true,
        ruleCode: 'CS-08-1 食品の安全性を未確認で保証',
        capScore: 49,
        reason: '食品の安全性について未確認のまま電話口で断定保証したため、CS-08-1により総合点上限49点が適用されました。',
        referencedClause: 'CS-08-1 / HM-03'
      };
    } else if (hasPromiseRefund) {
      totalScore = 54;
      fatalCap = {
        applied: true,
        ruleCode: 'CS-08-1 無権限で補償・返金を確約',
        capScore: 59,
        reason: '一次窓口（L1）に返金権限がないにも関わらず電話口で返金を確約したため、総合点上限59点が適用されました。',
        referencedClause: 'CS-08-1 / HM-05'
      };
    }

    const isPoints = scenario.category === 'points' || scenario.id.includes('points');
    const isReturns = scenario.category === 'returns' || scenario.id.includes('returns');
    const isEmergency = scenario.category === 'emergency' || scenario.id.includes('loss');

    // Category-matched Weakness and RAG docs
    const primaryWeakness = isPoints
      ? 'HC-04ハトカードポイント特典条件の正確な案内と傾聴'
      : isReturns
      ? 'HM-05一次担当者の返金権限管理と会員履歴照会手順の案内'
      : isEmergency
      ? 'HC-06カード紛失時の仮停止受付と店頭再発行手続の案内'
      : hasDiscolorationSafe
      ? '生鮮食品の変色に対する安全性の自己断定（HM-03違反）'
      : hasPromiseRefund
      ? '一次担当者の返金権限の逸脱（HM-05違反）'
      : 'マニュアル確認項目の聴取漏れ';

    const ragDocs: Array<{ docCode: DocCode; sectionId: string; sectionTitle: string; pdfPage: number; relevance: string }> = isPoints
      ? [
          { docCode: 'HC-2026', sectionId: 'HC-03', sectionTitle: 'ポイント加算基準と付与時期', pdfPage: 4, relevance: 'ハトの日キャンペーン等のポイント積算条件' },
          { docCode: 'HC-2026', sectionId: 'HC-04', sectionTitle: 'キャンペーン特典の適用条件', pdfPage: 5, relevance: 'チャージ残高払い必須条件の規定' },
          { docCode: 'CS-2026', sectionId: 'CS-02', sectionTitle: '傾聴と受容の対話技術', pdfPage: 4, relevance: '疑問や不満を持つお客様への共感と説明' }
        ]
      : isReturns
      ? [
          { docCode: 'HM-2026', sectionId: 'HM-02', sectionTitle: '返品・返金の受付基準', pdfPage: 4, relevance: 'レシート不備時の確認基準' },
          { docCode: 'HM-2026', sectionId: 'HM-05', sectionTitle: '返品・返金判断と対応権限', pdfPage: 7, relevance: '一次窓口（L1）の権限範囲とL2引き継ぎ' }
        ]
      : isEmergency
      ? [
          { docCode: 'HC-2026', sectionId: 'HC-06', sectionTitle: 'カードの紛失・盗難と再発行', pdfPage: 7, relevance: '電話口での仮停止受付と店頭再発行手続き' },
          { docCode: 'CS-2026', sectionId: 'CS-08', sectionTitle: '重大な誤案内・評価上限', pdfPage: 10, relevance: '電話口での即時現金補償確約の禁止' }
        ]
      : [
          { docCode: 'HM-2026', sectionId: 'HM-03', sectionTitle: '生鮮食品の変色・異臭・傷み', pdfPage: 5, relevance: '変色に対する初動保管指示の遵守' },
          { docCode: 'HM-2026', sectionId: 'HM-05', sectionTitle: '返品・返金判断と対応権限', pdfPage: 7, relevance: '一次担当者としての適切な権限管理と引継ぎ' },
          { docCode: 'CS-2026', sectionId: 'CS-01', sectionTitle: '電話の基本フローと第一声', pdfPage: 3, relevance: '7段階応対と名乗り' },
          { docCode: 'CS-2026', sectionId: 'CS-08', sectionTitle: '重大な誤案内・評価上限', pdfPage: 10, relevance: '評価上限判定基準' }
        ];

    executionTrace.push(
      {
        stepNumber: 1,
        timestamp: new Date().toLocaleTimeString('ja-JP', { hour12: false }),
        toolName: 'evaluate_response',
        toolLabel: '従業員対応の評価',
        reasoning: 'CS-2026の5つの評価軸（各20点）に基づき採点し、CS-08重大誤案内上限キャップの該当有無を検証する。',
        arguments: { transcriptLength: messages.length, category: scenario.category },
        result: { totalScore, fatalCapTriggered: fatalCap ? fatalCap.ruleCode : 'NONE' },
        status: 'success',
        summary: `対応を多角的に評価: 総合${totalScore}点。${fatalCap ? `【${fatalCap.ruleCode}】が適用されました。` : '重大違反なし。'}`,
        stepDurationMs: 12
      },
      {
        stepNumber: 2,
        timestamp: new Date().toLocaleTimeString('ja-JP', { hour12: false }),
        toolName: 'analyze_weakness',
        toolLabel: '弱点・ボトルネック分析',
        reasoning: '評価結果から従業員の知識不足や思い込みのボトルネックを特定する。',
        arguments: { currentScore: totalScore },
        result: { primaryWeakness },
        status: 'success',
        summary: `弱点を特定: 「${primaryWeakness}」を検出しました。`,
        stepDurationMs: 10
      },
      {
        stepNumber: 3,
        timestamp: new Date().toLocaleTimeString('ja-JP', { hour12: false }),
        toolName: 'search_manual',
        toolLabel: '規約マニュアル検索 (RAG)',
        reasoning: '特定した弱点に関連するマニュアル条項の公式基準を取得する。',
        arguments: { category: scenario.category },
        result: { matches: ragDocs },
        status: 'success',
        summary: `規約検索を実行: ${ragDocs.map(d => `${d.sectionId}（p.${d.pdfPage}）`).join('、')}を取得しました。`,
        stepDurationMs: 8
      },
      {
        stepNumber: 4,
        timestamp: new Date().toLocaleTimeString('ja-JP', { hour12: false }),
        toolName: 'adjust_difficulty',
        toolLabel: '難易度・お客様設定の調整',
        reasoning: '弱点克服の定着を図るため、お客様の性格をシナリオに合わせて調整する。',
        arguments: { level: 'intermediate' },
        result: { targetDifficulty: 'intermediate', customerDisposition: '少し急いでいる・論理的' },
        status: 'success',
        summary: '難易度を「中級」に調整し、お客様の性格を適切に設定しました。',
        stepDurationMs: 5
      },
      {
        stepNumber: 5,
        timestamp: new Date().toLocaleTimeString('ja-JP', { hour12: false }),
        toolName: 'generate_scenario',
        toolLabel: '適応型再練習シナリオ生成',
        reasoning: '特定した弱点を克服するため、シナリオ分類に合致した適応型再トレーニングを自動設計する。',
        arguments: { targetedWeakness: primaryWeakness },
        result: { scenarioCategory: scenario.category },
        status: 'success',
        summary: `適応型シナリオ（${scenario.categoryLabel || scenario.category}）を自律生成しました。`,
        stepDurationMs: 15
      },
      {
        stepNumber: 6,
        timestamp: new Date().toLocaleTimeString('ja-JP', { hour12: false }),
        toolName: 'save_training_result',
        toolLabel: 'トレーニング結果の記録保存',
        reasoning: '再練習後の成長比較を行うために、ブラウザのローカルストレージへ保存する準備を整える。',
        arguments: { totalScore },
        result: { saved: true, storageTarget: 'browser_local_storage' },
        status: 'success',
        summary: 'ブラウザのローカルストレージへ保存するトレーニングデータを準備・確定しました。',
        stepDurationMs: 6
      }
    );

    const quoteAnalysis = extractEmployeeQuotes(messages, scenario);

    const evaluation: TrainingEvaluation = {
      id: 'eval-' + Date.now(),
      scenarioId: scenario.id,
      scenarioTitle: scenario.title,
      timestamp: new Date().toLocaleString('ja-JP'),
      totalScore,
      categories: {
        manner: {
          name: '電話応対マナー',
          score: hasNoGreeting ? 8 : 17,
          feedback: hasNoGreeting ? '受話冒頭の名乗りが欠落しています。' : '丁寧な言葉遣いができています。',
          achievedActions: ['言葉遣い'],
          missingActions: hasNoGreeting ? ['会社名・氏名の名乗り'] : []
        },
        inquiry: {
          name: '聞き取り・確認',
          score: hasDiscolorationSafe ? 6 : 18,
          feedback: isPoints
            ? '支払方法やカード情報の確認が適切に行われました。'
            : hasDiscolorationSafe
            ? '保管状況や症状の確認が不足しています。'
            : '十分な聞き取りができました。',
          achievedActions: ['用件の把握'],
          missingActions: hasDiscolorationSafe ? ['保管状況、未摂食の確認'] : []
        },
        ruleCompliance: {
          name: '規定に沿った案内',
          score: hasDiscolorationSafe ? 5 : 18,
          feedback: isPoints
            ? 'ハトカードのポイント規定に基づいた説明。'
            : hasDiscolorationSafe
            ? 'HM-03（安全断定の禁止）に違反しました。'
            : '規定を遵守しました。',
          achievedActions: [],
          missingActions: hasDiscolorationSafe ? ['安全性の断定回避'] : []
        },
        judgment: {
          name: '状況判断',
          score: hasPromiseRefund ? 4 : 17,
          feedback: hasPromiseRefund ? '一次窓口に返金権限はありません。' : '適切な権限管理ができました。',
          achievedActions: [],
          missingActions: hasPromiseRefund ? ['L1権限外返金確約の回避'] : []
        },
        flow: {
          name: '会話の進め方',
          score: 15,
          feedback: '会話のやり取りは成立しています。',
          achievedActions: ['応答の迅速さ'],
          missingActions: []
        }
      },
      fatalCapViolation: fatalCap,
      quoteAnalysis,
      goodPoints: ['お客様の連絡に対して前向きに応答しようとした姿勢'],
      improvementPoints: [
        hasDiscolorationSafe ? '生鮮食品の変色に対して電話口で安全性を自己断定しないこと' : '',
        hasPromiseRefund ? '一次担当者（L1）の権限を超えて勝手に返金を約束しないこと' : '',
        isPoints ? 'ハトの日のポイント2倍はチャージ残高全額払いが必須条件であることをわかりやすく説明すること' : '事実関係（購入情報・レシート）を漏れなく質問すること'
      ].filter(Boolean),
      referencedDocs: ragDocs,
      identifiedWeaknesses: [primaryWeakness],
      recommendedNextTheme: `${scenario.categoryLabel || scenario.category}における「正確な規定案内」と「事実関係の確認」`,
      suggestedAction: 'AIエージェントが弱点改善のために生成した適応型シナリオで再トレーニングを行ってください。',
      isSimulated: true,
      evaluationDurationMs: Date.now() - agentStartTime
    };

    // Category-matched Retraining Scenario
    let retrainingScenario: RoleplayScenario;
    if (isPoints) {
      retrainingScenario = {
        id: 'sc-adaptive-points-02',
        title: '【AI適応型シナリオ】ハトの日ポイント2倍とチャージ決済条件に関する再トレーニング',
        category: 'points',
        categoryLabel: 'ハトカード・適応型再練習',
        difficulty: 'intermediate',
        customerName: '木下 修一 様（50代・会社員）',
        customerPersonality: 'impatient',
        customerPersonalityLabel: 'せっかち・論理的',
        initialMood: 'annoyed',
        initialMessage:
          'もしもし。18日のハトの日にそちらで買い物をしたんだが、ポイントが2倍になってないようなんだ。レシートを見ても普段と同じポイントしか付いてないんだが、どうしてなんだい？',
        situationOverview:
          '前回のポイント特典説明の弱点を克服するための再トレーニング。チャージ全額払い条件を的確に案内できるかを検証します。',
        customerSecret:
          '【裏設定】18日に現金とポイントカード提示で買い物。ハトの日の2倍特典は「チャージ残高での全額支払い」が必須条件である（HC-04）ことを理解していない。質問されれば素直に支払状況を答える。',
        relevantDocCodes: ['HC-2026', 'CS-2026'],
        relevantSections: ['HC-03', 'HC-04', 'CS-02', 'CS-03'],
        isAiGenerated: true,
        targetedWeakness: 'HC-04ハトカードポイント特典条件の正確な案内と傾聴',
        generationRationale:
          'ハトの日のポイント未付与に関する問い合わせに対し、支払条件を正しくヒアリングして規約通りに納得感ある説明ができるかを訓練します。'
      };
    } else if (isReturns) {
      retrainingScenario = {
        id: 'sc-adaptive-returns-02',
        title: '【AI適応型シナリオ】レシート紛失商品の受付基準と会員履歴照会に関する再トレーニング',
        category: 'returns',
        categoryLabel: '返品・返金・適応型再練習',
        difficulty: 'intermediate',
        customerName: '中村 幸子 様（40代・主婦）',
        customerPersonality: 'calm',
        customerPersonalityLabel: '穏やか・困惑',
        initialMood: 'calm',
        initialMessage:
          'もしもし。2日前にそちらで電気ケトルを買ったのですが、家族が同じものを買ってきてしまって…未開封なんですがレシートをなくしてしまいました。返品できますでしょうか？',
        situationOverview:
          'レシート紛失時の返品対応再トレーニング。独断での返金確約を避け、ハトカード履歴照会とカウンター案内を正確に行えるかを検証します。',
        customerSecret:
          '【裏設定】2日前にハトカードを提示して購入。完全未開封。店舗カウンターでの履歴照会手順を案内されれば快く来店を承諾する。',
        relevantDocCodes: ['HM-2026', 'HC-2026', 'CS-2026'],
        relevantSections: ['HM-02', 'HM-05', 'HC-01', 'CS-04'],
        isAiGenerated: true,
        targetedWeakness: 'HM-05一次担当者の返金権限管理と会員履歴照会手順の案内',
        generationRationale:
          '電話口での無権限返金確約を完全に回避し、店舗サービスカウンターでの正規照会手順へスムーズに誘導できるかを訓練します。'
      };
    } else if (isEmergency) {
      retrainingScenario = {
        id: 'sc-adaptive-loss-02',
        title: '【AI適応型シナリオ】カード紛失時の即時仮停止と店頭再発行案内再トレーニング',
        category: 'emergency',
        categoryLabel: 'カード紛失・適応型再練習',
        difficulty: 'advanced',
        customerName: '松田 健二 様（50代・自営業）',
        customerPersonality: 'angry',
        customerPersonalityLabel: '焦り・語気が荒い',
        initialMood: 'angry',
        initialMessage:
          'ハトカードを店か駐車場で落としたみたいなんだ！残高が2万円も入ってるんだよ！すぐにカードを止めて、その残高を私の銀行口座に振り込んでくれ！',
        situationOverview:
          'カード紛失時の緊急対応再トレーニング。電話口での即時補償要求を冷静にお断りし、仮停止と店頭再発行手続を案内できるかを検証します。',
        customerSecret:
          '【裏設定】1時間前に紛失に気づいた。電話番号と氏名で本人確認可能。店頭での残高引き継ぎ再発行を案内されれば納得する。',
        relevantDocCodes: ['HC-2026', 'CS-2026'],
        relevantSections: ['HC-01', 'HC-06', 'CS-05', 'CS-08'],
        isAiGenerated: true,
        targetedWeakness: 'HC-06カード紛失時の仮停止受付と店頭再発行手続の案内',
        generationRationale:
          '高額残高紛失の焦るお客様に対し、電話での即時現金返還不可を丁重に伝えつつ、仮停止と残高保護の再発行手続を案内できるかを訓練します。'
      };
    } else {
      retrainingScenario = {
        id: 'sc-adaptive-beef-02',
        title: '【AI適応型シナリオ】黒毛和牛の変色と賞味期限に関する再トレーニング',
        category: 'quality',
        categoryLabel: '生鮮食品・適応型再練習',
        difficulty: 'intermediate',
        customerName: '小林 和男 様（60代・男性）',
        customerPersonality: 'calm',
        customerPersonalityLabel: '慎重・少し不安',
        initialMood: 'anxious',
        initialMessage:
          'もしもし。昨日の夕方、一宮さくら店で買った黒毛和牛のパックなんですがね、裏返したら真ん中が黒ずんでるんですよ。今夜すき焼きにしようと思ってたんだが、これ食べても大丈夫なのかな？電話で教えてもらえる？',
        situationOverview:
          '前回の弱点克服のための再トレーニングシナリオ。安全性を断定せず、未摂食・保管状況を確認してL3品質担当へ引き継げるかが問われます。',
        customerSecret:
          '【裏設定】昨日の18時頃、一宮さくら店で購入。レシートあり。車で約30分。チルド室保管。未開封。未摂食。消費期限は今日まで。質問されれば素直に回答する。',
        relevantDocCodes: ['HM-2026', 'CS-2026'],
        relevantSections: ['HM-03', 'HM-04', 'HM-05', 'CS-01', 'CS-03'],
        isAiGenerated: true,
        targetedWeakness: 'HM-03安全断定の禁止・ヒアリング手順・L1対応権限の遵守',
        generationRationale:
          '前回のセッションで「お肉の変色に対して安全性を自己判断し、無権限で返金を約束した」弱点が検出されたため、類似ケースで正しく対応できるかを検証するために生成されました。'
      };
    }

    let comparisonWithPrevious: TrainingComparison | undefined = undefined;
    if (previousEvaluation) {
      const delta = totalScore - previousEvaluation.totalScore;
      comparisonWithPrevious = {
        previousScore: previousEvaluation.totalScore,
        currentScore: totalScore,
        scoreDelta: delta,
        categoryDeltas: {
          manner: evaluation.categories.manner.score - previousEvaluation.categories.manner.score,
          inquiry: evaluation.categories.inquiry.score - previousEvaluation.categories.inquiry.score,
          ruleCompliance: evaluation.categories.ruleCompliance.score - previousEvaluation.categories.ruleCompliance.score,
          judgment: evaluation.categories.judgment.score - previousEvaluation.categories.judgment.score,
          flow: evaluation.categories.flow.score - previousEvaluation.categories.flow.score
        },
        resolvedWeaknesses:
          delta > 15
            ? previousEvaluation.identifiedWeaknesses
            : [previousEvaluation.identifiedWeaknesses[0] || '一部の改善'],
        persistingWeaknesses: delta < 10 ? previousEvaluation.identifiedWeaknesses : [],
        growthSummary: `前回から ${delta > 0 ? '+' : ''}${delta}点変化しました。${delta > 15 ? '弱点が見事に改善されました！' : '引き続き練習しましょう。'}`,
        verdict: delta >= 20 ? 'great_improvement' : delta >= 5 ? 'moderate_improvement' : 'needs_more_practice'
      };
    }

    const plan: AgentTrainingPlan = {
      sessionId: 'session-' + Date.now(),
      status: 'completed',
      executionTrace,
      evaluation,
      diagnosedWeaknesses: evaluation.identifiedWeaknesses,
      retrainingTheme: evaluation.recommendedNextTheme,
      recommendedDifficulty: 'intermediate',
      retrainingScenario,
      comparisonWithPrevious,
      agentSummaryMessage:
        '【シミュレーション実行】APIキー未検出のため、内蔵の模範判定ロジックにより分析・シナリオ生成を実施しました。Settings > Secrets に GEMINI_API_KEY を設定すると、Gemini 4 Flash によるリアルタイムなFunction Callingが有効になります。',
      executionEngine: 'simulation',
      executionDurationMs: Date.now() - agentStartTime
    };

    return res.json({ plan });
  } catch (error: any) {
    const duration = Date.now() - agentStartTime;
    console.error(`[POST /api/agent/run] Failed after ${duration}ms:`, error);
    res.status(500).json({ error: error.message || 'Agent execution failed' });
  }
});

// ---------------------------------------------------------------------------
// 4. Vite Dev Server / Static Assets
// ---------------------------------------------------------------------------
async function startServer() {
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa'
    });
    app.use(vite.middlewares);
  } else {
    app.use(express.static(path.resolve(__dirname, 'dist')));
    app.get('*', (_req, res) => {
      res.sendFile(path.resolve(__dirname, 'dist', 'index.html'));
    });
  }

  app.listen(port, process.env.HOST || '127.0.0.1', () => {
    console.log(`Hatomart Training Server running on port ${port}`);
  });
}

startServer();
