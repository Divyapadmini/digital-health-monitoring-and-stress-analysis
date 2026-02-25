/**
 * =====================================================================
 * FACIAL EXPRESSION RECOGNITION - Main JavaScript File
 * =====================================================================
 * This file handles all client-side logic for the facial expression 
 * recognition and stress detection system, including:
 * - Video capture and emotion detection
 * - Audio processing for voice stress analysis
 * - Chat-based assessment system
 * - Blood pressure tracking
 * - Stress calculation and visualization
 * - Countdown timers and reliability tracking
 */

/* =====================================================================
   ==================== DOM ELEMENT REFERENCES =======================
   ===================================================================== */
const video = document.getElementById("video"),
      overlay = document.getElementById("overlay"),
      ctx = overlay.getContext("2d"),
      emotionText = document.getElementById("emotionText"),
      confidenceText = document.getElementById("confidenceText"),
      mentalState = document.getElementById("mentalState"),
      startBtn = document.getElementById("startBtn"),
      stopBtn = document.getElementById("stopBtn"),
      languageSelectCard = document.getElementById("languageSelectCard");

/* =====================================================================
   ==================== SESSION STATE VARIABLES =======================
   ===================================================================== */
let selectedLanguage = "en", stream = null, intervalId = null, sessionTimeout = null,
    sending = false, sessionStart = null, sessionDuration = 0, countdownInterval = null,
    sessionId = null, sessionInitialized = false;

/* =====================================================================
   ==================== LANGUAGE INITIALIZATION ========================
   ===================================================================== */

/**
 * Handles language selection confirmation
 * - Stores selected language for intervention responses
 * - Enables camera "Start" button
 * - Checks if BP readings exist to conditionally show BP input card
 */
document.getElementById("confirmLanguage").onclick = async () => {
  selectedLanguage = document.getElementById("selectedLanguage").value;
  console.log(`[Language] Selected: ${selectedLanguage}`);
  
  try {
    const bpData = await fetch('/api/bp').then(r => r.json()).catch(() => []);
    const bpCard = document.getElementById('bpInputCard');
    bpCard.style.display = (Array.isArray(bpData) && bpData.length > 0) ? 'none' : 'block';
  } catch (e) {
    document.getElementById('bpInputCard').style.display = 'block';
  }
  // Only enable camera start button
  startBtn.disabled = false;
};

/* =====================================================================
   ==================== VIDEO CAPTURE & STREAMING =======================
   ===================================================================== */

/**
 * Initializes camera access and begins video streaming
 * - Requests user camera permission
 * - Sets video source to captured stream
 * - Prepares overlay canvas for drawing emotion indicators
 */
async function startCamera() {
  stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 640 }, height: { ideal: 480 } } });
  video.srcObject = stream;
  // Wait for video to load and resize canvas to match
  await new Promise(resolve => {
    video.onloadedmetadata = () => {
      overlay.width = video.videoWidth;
      overlay.height = video.videoHeight;
      resolve();
    };
  });
  await video.play();
}

/**
 * Stops camera stream and clears video display
 * - Terminates all video tracks
 * - Clears overlay canvas
 * - Frees up camera resources
 */
function stopCamera() {
  if (stream) stream.getTracks().forEach(t => t.stop());
  stream = null;
  video.srcObject = null;
  ctx.clearRect(0, 0, overlay.width, overlay.height);
}

/* =====================================================================
   ==================== FACIAL EMOTION DETECTION ======================
   ===================================================================== */

/**
 * Sends current video frame to backend for emotion detection
 * - Captures video frame and resizes to 320x240
 * - Sends to /api/facial/predict endpoint as JPEG
 * - Updates emotion display and chart on successful response
 * - Prevents duplicate requests while processing
 */
async function sendFrame() {
  if (!stream || sending) return;
  sending = true;
  try {
    overlay.width = video.videoWidth;
    overlay.height = video.videoHeight;
    const temp = document.createElement("canvas");
    temp.width = 320;
    temp.height = 240;
    temp.getContext("2d").drawImage(video, 0, 0, 320, 240);
    const res = await fetch("/api/facial/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: temp.toDataURL("image/jpeg"), session_id: sessionId })
    });
    if (res.ok) drawOverlay(await res.json());
    else console.warn('Facial predict returned:', res.status);
  } catch (e) {
    console.warn('Error sending frame:', e);
  } finally {
    sending = false;
  }
}

/**
 * Updates UI with detected emotion information
 * - Displays detected emotion label
 * - Shows confidence percentage
 * - Updates mental state description
 * - Records emotion in history chart
 * - Only updates if face was actually detected
 */
function drawOverlay(d) {
  ctx.clearRect(0, 0, overlay.width, overlay.height);
  
  // Only update emotion display if face was actually detected
  if (d.face_detected === false) {
    emotionText.innerText = "No Face Detected";
    confidenceText.innerText = "Position your face in front of the camera";
    mentalState.innerText = "Waiting for face...";
    return;
  }
  
  emotionText.innerText = d.emotion || "—";
  confidenceText.innerText = d.confidence ? `Confidence: ${d.confidence.toFixed(1)}%` : "Confidence: —";
  mentalState.innerText = d.mental_state || "Analyzing…";
  if (d.emotion && d.confidence !== undefined) updateChart(d.emotion.toLowerCase(), d.confidence);
}

/* =====================================================================
   ==================== EMOTION CHART & VISUALIZATION ==================
   ===================================================================== */

/**
 * Color mapping for different emotions
 * - Used to ensure consistent coloring across charts
 * - Helps users identify emotion trends visually
 */
const EMOTION_COLORS = { happy: '#FFB74D', sad: '#42A5F5', neutral: '#9E9E9E', angry: '#EF5350', surprised: '#AB47BC', disgust: '#8D6E63', fear: '#7E57C2' };

/**
 * Generates deterministic color from string hash
 * - Fallback for emotions not in predefined color map
 * - Ensures same emotion always gets same color
 */
function stringToColor(str) {
  let h = 0;
  for (let i = 0; i < str.length; i++) h = (h << 5) - h + str.charCodeAt(i);
  const c = (h & 0x00FFFFFF).toString(16).toUpperCase();
  return `#${'00000'.slice(0, 6 - c.length)}${c}`;
}

/**
 * Chart.js instance for real-time emotion tracking
 * - Maintains line chart of emotion detections over time
 * - Updates dynamically as new frames are processed
 * - Shows confidence levels for each emotion
 */
const chart = new Chart(document.getElementById("emotionChart"), {
  type: "line",
  data: { labels: [], datasets: [] },
  options: { animation: false, interaction: { mode: 'nearest', intersect: false }, elements: { point: { radius: 3 } }, scales: { y: { min: 0, max: 100 } } }
});

/**
 * Retrieves color for emotion from predefined map or generates one
 */
function getColorForEmotion(emotion) {
  return EMOTION_COLORS[emotion] || stringToColor(emotion || 'grey');
}

/**
 * Updates emotion detection chart with new data point
 * - Creates dataset for emotion if it doesn't exist
 * - Maintains rolling window of max 40 data points
 * - Updates chart visualization in real-time
 */
function updateChart(emotion, value) {
  if (!emotion) return;
  const label = emotion.toLowerCase();
  let ds = chart.data.datasets.find(d => d.label === label);
  if (!ds) {
    const color = getColorForEmotion(label);
    ds = { label, data: [], fill: false, borderColor: color, backgroundColor: color, pointBackgroundColor: color, tension: 0.3 };
    chart.data.datasets.push(ds);
  }
  chart.data.labels.push("");
  chart.data.datasets.forEach(d => d.data.push(d.label === label ? value : null));
  // Keep max 40 points to prevent memory bloat
  const maxPoints = 40;
  chart.data.datasets.forEach(d => { if (d.data.length > maxPoints) d.data.shift(); });
  while (chart.data.labels.length > maxPoints) chart.data.labels.shift();
  chart.update();
}

/* =====================================================================
   ==================== SESSION CONTROL ==========================
   ===================================================================== */

/**
 * Starts facial expression recognition session
 * - Initializes video capture and frame polling (every 900ms)
 * - Starts audio processing for voice stress analysis
 * - Enables countdown timer
 * - Automatically stops session after configured duration
 */
startBtn.onclick = async () => {
  // Prevent double-click
  if (intervalId !== null) {
    console.warn('[Camera] Camera already started');
    return;
  }
  
  if (!sessionId) {
    alert('Session not initialized. Please try again.');
    return;
  }
  
  try {
    console.log('[Session] ========== START CAMERA ==========');
    console.log('[Session] Using existing session:', sessionId);
    
    // Start camera
    console.log('[Camera] Initializing camera...');
    await startCamera();
    console.log('[Camera] ✓ Camera ready - streaming video');
    
    // Start frame polling for facial emotion detection
    intervalId = setInterval(sendFrame, 900);
    mentalState.innerText = "Camera ready - detecting emotions...";
    
    // Get session duration
    const duration = +document.getElementById("sessionTimer").value || 120;
    sessionStart = Date.now();
    sessionDuration = duration;
    
    // Start countdown timer
    console.log('[Timer] Starting countdown:', duration, 'seconds');
    startCountdown();
    
    // Start audio processing
    console.log('[Audio] Starting audio processing...');
    try {
      startAudioProcessing();
      console.log('[Audio] ✓ Audio active - listening for voice stress');
    } catch(e) {
      console.warn('[Audio] ⚠ Audio failed:', e);
    }
    
    // Schedule auto-stop
    sessionTimeout = setTimeout(() => {
      console.log('[Timer] ⏰ Session expired - auto-stopping');
      stopSession();
    }, duration * 1000);
    
    console.log('[========== DATA COLLECTION ACTIVE ==========]');
    console.log('[Collecting] Facial: YES | Audio: YES | Chat: Ongoing | BP: Optional');
    
    // Update button states
    startBtn.disabled = true;
    startBtn.innerText = "Camera Active";
    stopBtn.disabled = false;
    document.getElementById('liveCountdown').style.display = 'block';
    
  } catch (e) {
    console.error('[Camera] Error:', e);
    alert('Error starting camera: ' + e.message);
    mentalState.innerText = "Error: " + e.message;
  }
};

/**
 * Stops session immediately
 * - Clears all timers and intervals
 * - Stops camera and audio streams
 * - Calls server to finalize session and calculate stress scores
 * - Displays session summary and intervention recommendations
 */
stopBtn.onclick = async () => {
  console.log('[Session] Stopping session...');
  await stopSession();
};

/**
 * Internal session stop handler (called by stopBtn)
 * - Notifies server to stop session
 * - Receives final stress calculations and mental status
 * - Displays session summary and intervention resources
 */
async function stopSession() {
  clearInterval(intervalId);
  clearTimeout(sessionTimeout);
  intervalId = null;
  stopCountdown();
  stopAudioProcessing();
  stopCamera();
  stopBPPolling();

  // Update UI
  mentalState.innerText = "Session ending...";
  startBtn.disabled = false;
  startBtn.innerText = "Start Camera";
  document.getElementById('liveCountdown').style.display = 'none';

  // Check if session was actually created
  if (!sessionId) {
    console.warn('[Session] No active session to stop');
    alert('No active session to stop.');
    return;
  }

  console.log('[========== SESSION STOPPING ==========]');
  console.log('[Session] Session ID:', sessionId);
  console.log('[Session] Sending data to backend...');
  
  try {
    const res = await fetch("/api/facial/session/stop", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, language: selectedLanguage })
    });
    
    if (!res.ok) {
      console.error('[Session] Stop failed - Status:', res.status);
      alert('Error ending session (Status ' + res.status + '). Please try again.');
      return;
    }
    
    const data = await res.json();
    console.log('[========== SESSION COMPLETE ==========]');
    console.log('[Result] Stress Level:', data.stress_level + '%');
    console.log('[Result] Breakdown:', data.breakdown);
    console.log('[Result] Mental Status:', data.mental_status);

    // Always show summary
    showSessionSummary(data);

    if (data.intervention) {
      console.log('[Result] Showing intervention...');
      showIntervention(data);
    }
    
    // Reset sessionId for next session
    sessionId = null;
    console.log('[Session] Ready for new session');
  } catch (e) {
    console.error('[Session] Error ending:', e);
    alert('Error ending session: ' + e.message);
  }
}

/* =====================================================================
   ==================== SESSION SUMMARY & DISPLAY =======================
   ===================================================================== */

/**
 * Displays session summary with mental status and stress metrics
 * - Shows overall mental health status from server analysis
 * - Displays stress percentage with color-coded circle indicator
 * - Shows dominant emotion detected during session
 * - Updates session runtime based on elapsed time
 */
function showSessionSummary(data) {
  document.getElementById("sessionSummary").style.display = "block";
  document.getElementById("summaryStatus").innerText = data.mental_status || "—";
  const stressVal = (data.stress_level !== undefined && data.stress_level !== null) ? Number(data.stress_level) : null;
  const stressLabel = (stressVal === null || isNaN(stressVal)) ? '—' : `${stressVal}%`;
  document.getElementById("summaryStress").innerText = stressLabel;
  // Color and fill the stress circle proportionally
  const stressCircle = document.getElementById('stressCircle');
  if (stressCircle && stressVal !== null && !isNaN(stressVal)) {
    const full = parseFloat(stressCircle.getAttribute('data-full')) || (2 * Math.PI * 60);
    const ratio = Math.max(0, Math.min(1, stressVal / 100));
    stressCircle.style.strokeDashoffset = (full * (1 - ratio)).toString();
    let strokeColor = '#4caf50';
    if (stressVal >= 70) strokeColor = '#f44336';
    else if (stressVal >= 40) strokeColor = '#ffb300';
    stressCircle.style.stroke = strokeColor;
  }
  document.getElementById("summaryEmotion").innerText = data.dominant_emotion || "—";
  
  // Display stress breakdown by modality
  const breakdown = data.breakdown || {};
  const facialStress = Number(breakdown.facial !== undefined ? breakdown.facial : 0);
  const audioStress = Number(breakdown.audio !== undefined ? breakdown.audio : 0);
  const textStress = Number(breakdown.text !== undefined ? breakdown.text : 0);
  const bpStress = Number(breakdown.bp !== undefined ? breakdown.bp : 0);
  
  document.getElementById('modalityFacial').innerText = Math.round(facialStress) + '%';
  document.getElementById('modalityAudio').innerText = Math.round(audioStress) + '%';
  document.getElementById('modalityText').innerText = Math.round(Math.min(100, textStress)) + '%';
  document.getElementById('modalityBp').innerText = Math.round(bpStress) + '%';
  
  // Update session runtime
  const runLabel = document.getElementById('summaryCountdownLabel');
  const runCircle = document.getElementById('summaryCountdownCircle');
  let elapsed = (typeof sessionStart === 'number') ? Math.floor((Date.now() - sessionStart) / 1000) : 0;
  if ((!elapsed || elapsed <= 0) && (data.elapsed_seconds || data.session_seconds)) elapsed = Number(data.elapsed_seconds || data.session_seconds || 0);
  // Format time as HH:MM:SS or MM:SS
  const fmt = (s) => {
    s = Math.max(0, Number(s) || 0);
    const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
    if (h > 0) return `${h}:${String(m).padStart(2, '0')}:${String(sec).padStart(2, '0')}`;
    return `${m}:${String(sec).padStart(2, '0')}`;
  };
  if (runLabel) runLabel.innerText = fmt(elapsed) + ' run';
  if (runCircle) {
    const full = parseFloat(runCircle.getAttribute('data-full')) || (2 * Math.PI * 30);
    if (sessionDuration && sessionDuration > 0) {
      const r = Math.max(0, Math.min(1, elapsed / sessionDuration));
      runCircle.style.strokeDashoffset = (full * (1 - r)).toString();
    } else runCircle.style.strokeDashoffset = (full * 1).toString();
  }
}

/* =====================================================================
   ==================== COUNTDOWN TIMER =============================
   ===================================================================== */

/**
 * Starts real-time countdown timer for session duration
 * - Displays remaining time on two circular indicators
 * - Updates every 250ms for smooth animation
 * - Shows small circle (56px) for quick reference
 * - Shows large circle (90px) for summary display
 */
function startCountdown() {
  updateCountdown();
  if (countdownInterval) clearInterval(countdownInterval);
  countdownInterval = setInterval(updateCountdown, 250);
}

/**
 * Stops countdown timer and resets visual elements
 * - Clears interval and resets circle dash offsets
 * - Called when session ends or is manually stopped
 */
function stopCountdown() {
  if (countdownInterval) { clearInterval(countdownInterval); countdownInterval = null; }
  const liveCircle = document.getElementById('liveCountdownCircle');
  const liveLabel = document.getElementById('liveCountdownLabel');
  if (liveCircle) liveCircle.style.strokeDashoffset = liveCircle.getAttribute('data-full') || liveCircle.style.strokeDasharray || 150.72;
  if (liveLabel) liveLabel.innerText = '0s';
  const sumCircle = document.getElementById('summaryCountdownCircle');
  const sumLabel = document.getElementById('summaryCountdownLabel');
  if (sumCircle) sumCircle.style.strokeDashoffset = sumCircle.getAttribute('data-full') || sumCircle.style.strokeDasharray || 188.4;
  if (sumLabel) sumLabel.innerText = '0s';
}

/**
 * Updates countdown display elements
 * - Calculates remaining time from session start
 * - Updates both small and large circular indicators
 * - Uses SVG stroke-dashoffset for circular progress visualization
 */
function updateCountdown() {
  if (!sessionStart || !sessionDuration) return;
  const elapsed = Math.floor((Date.now() - sessionStart) / 1000);
  const remaining = Math.max(0, sessionDuration - elapsed);
  // Live small circle (56px)
  const liveCircle = document.getElementById('liveCountdownCircle');
  const liveLabel = document.getElementById('liveCountdownLabel');
  if (liveCircle) {
    const full = parseFloat(liveCircle.getAttribute('data-full')) || (2 * Math.PI * 24);
    const ratio = Math.max(0, remaining / sessionDuration);
    liveCircle.style.strokeDashoffset = (full * (1 - ratio)).toString();
    liveCircle.setAttribute('data-full', full);
  }
  if (liveLabel) liveLabel.innerText = `${remaining}s`;
  // Summary big circle (90px)
  const sumCircle = document.getElementById('summaryCountdownCircle');
  const sumLabel = document.getElementById('summaryCountdownLabel');
  if (sumCircle) {
    const full = parseFloat(sumCircle.getAttribute('data-full')) || (2 * Math.PI * 30);
    const ratio = Math.max(0, remaining / sessionDuration);
    sumCircle.style.strokeDashoffset = (full * (1 - ratio)).toString();
    sumCircle.setAttribute('data-full', full);
  }
  if (sumLabel) sumLabel.innerText = `${remaining}s`;
}

/* =====================================================================
   ==================== AUDIO PROCESSING ==============================
   ===================================================================== */

let audioCtx = null, analyser = null, mediaStream = null, audioInterval = null, dataArray = null, bufferLength = 0;

/**
 * Initializes audio stream capture and processing
 * - Requests microphone permission from user
 * - Sets up Web Audio API for real-time audio analysis
 * - Begins polling audio frames every 800ms
 * - Sends audio data to /api/facial/audio_frame for ML-based stress detection
 * - Detects silence and skips processing when needed
 */
function startAudioProcessing() {
  if (audioInterval) return;
  navigator.mediaDevices.getUserMedia({ audio: true }).then(s => {
    mediaStream = s;
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    const src = audioCtx.createMediaStreamSource(s);
    analyser = audioCtx.createAnalyser();
    analyser.fftSize = 4096;  // Increased from 2048 for more data per frame
    src.connect(analyser);
    bufferLength = analyser.fftSize;
    dataArray = new Float32Array(bufferLength);
    audioInterval = setInterval(async () => {
      try {
        analyser.getFloatTimeDomainData(dataArray);
        // Calculate audio energy to detect silence
        let sum = 0;
        for (let i = 0; i < dataArray.length; i++) sum += dataArray[i] * dataArray[i];
        const energy = Math.sqrt(sum / dataArray.length);
        const SILENCE_THRESHOLD = 0.005;
        if (energy < SILENCE_THRESHOLD) {
          const audioStressEl = document.getElementById('audioStressScore');
          if (audioStressEl) { audioStressEl.innerText = '0%'; audioStressEl.style.color = '#4caf50'; }
          const vsEl = document.getElementById('voiceStatus');
          if (vsEl) vsEl.innerText = 'Voice analyzer: active (Silent)';
          return;
        }
        // Convert Float32Array to Int16Array then base64
        const audioInt16 = new Int16Array(dataArray.length);
        for (let i = 0; i < dataArray.length; i++) {
          audioInt16[i] = Math.max(-1, Math.min(1, dataArray[i])) < 0 ? dataArray[i] * 0x8000 : dataArray[i] * 0x7FFF;
        }
        let binary = '';
        for (let i = 0; i < audioInt16.length; i++) binary += String.fromCharCode(audioInt16[i] & 0xFF, (audioInt16[i] >> 8) & 0xFF);
        const base64Audio = btoa(binary);
        // Send to backend for trained model analysis
        try {
          const resp = await fetch('/api/facial/audio_frame', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ audio: base64Audio, sample_rate: audioCtx.sampleRate, session_id: sessionId }) });
          const result = await resp.json();
          
          const audioStressEl = document.getElementById('audioStressScore');
          const vsEl = document.getElementById('voiceStatus');
          
          // Display stress score and confidence when available
          if (result.success && result.stress_score !== undefined && result.stress_score !== null) {
            if (audioStressEl) {
              const stressScore = result.stress_score || 30;
              const confidence = result.confidence || 50;
              const stressLevel = result.stress_level || 'Analyzing';
              audioStressEl.innerText = `${stressScore}% | ${stressLevel} (Conf: ${confidence}%)`;
              let color = '#4caf50';
              if (stressScore >= 70) color = '#f44336';
              else if (stressScore >= 50) color = '#ff9800';
              else if (stressScore >= 30) color = '#ffb300';
              audioStressEl.style.color = color;
              dataTracking.audio = stressScore;
            }
            if (vsEl) {
              const emotion = result.emotion || 'analyzing';
              vsEl.innerText = `Voice analyzer: Active | ${emotion.toUpperCase()}`;
            }
          } else if (result.success) {
            // Still collecting audio (no stress_score yet)
            if (audioStressEl) {
              audioStressEl.innerText = 'Collecting... (analyzing pitch, energy, tone)';
              audioStressEl.style.color = '#9E9E9E';
            }
            if (vsEl) {
              vsEl.innerText = 'Voice analyzer: Building baseline (speak normally)...';
            }
          }
        } catch (e) { console.warn('audio frame send error', e); }
      } catch (e) { console.warn('audio processing error', e); }
    }, 500);  // Increased from 800ms for faster audio collection
  }).catch(err => { 
    console.warn('audio permission denied', err);
    const vsEl = document.getElementById('voiceStatus');
    if (vsEl) vsEl.innerText = 'Voice analyzer: permission denied';
  });
}

/**
 * Stops audio processing and closes audio context
 * - Clears audio interval timer
 * - Stops all microphone tracks
 * - Closes Web Audio API context to free resources
 */
function stopAudioProcessing() {
  if (audioInterval) { clearInterval(audioInterval); audioInterval = null; }
  if (mediaStream) { mediaStream.getTracks().forEach(t => t.stop()); mediaStream = null; }
  if (audioCtx) { try { audioCtx.close(); } catch (e) { } audioCtx = null; }
  const vsEl = document.getElementById('voiceStatus');
  if (vsEl) vsEl.innerText = 'Voice analyzer: stopped';
}

function stopBPPolling() {
  // No active BP polling currently; kept as placeholder for future use
  // In case BP monitoring is added in the future, add cleanup here
}

/* =====================================================================
   ==================== INTERVENTION DISPLAY =============================
   ===================================================================== */

/**
 * Displays recommended interventions based on stress assessment
 * - Shows guided relaxation video (YouTube)
 * - Recommends calming music playlist (Spotify)
 * - Converts YouTube URLs to embed format
 * - Provides fallback links if embeds unavailable
 * - Fetches YouTube metadata (title, author) for context
 */
function showIntervention(data) {
  document.getElementById("interventionCard").style.display = "block";
  const iv = data.intervention || data || {};
  const yFrame = document.getElementById("youtubeFrame");
  const sFrame = document.getElementById("spotifyFrame");
  yFrame.allow = "accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture";
  yFrame.allowFullscreen = true;
  sFrame.allow = "encrypted-media";
  sFrame.allowFullscreen = true;
  // Extract URLs from various possible field names
  const yGuided = iv.youtube_guided || iv.youtubeGuided || iv.youtube_guided_en || iv.youtube || iv.youtube_url || "";
  const spUrl = iv.spotify || iv.spotify_url || iv.spotify_en || iv.spotify_url_en || "";
  const guidedLinkEl = document.getElementById('guidedLink');
  const spotifyLinkEl = document.getElementById('spotifyLink');
  if (yGuided) {
    yFrame.src = toYouTubeEmbed(yGuided);
    if (guidedLinkEl) guidedLinkEl.innerHTML = `<a href="${yGuided}" target="_blank">↗ Open in YouTube</a>`;
  } else {
    yFrame.src = '';
    if (guidedLinkEl) guidedLinkEl.innerHTML = `Video unavailable. <a target="_blank" href="https://www.youtube.com">Open YouTube</a>`;
  }
  if (spUrl) {
    sFrame.src = spUrl;
    if (spotifyLinkEl) spotifyLinkEl.innerHTML = `<a href="${spUrl}" target="_blank">↗ Open on Spotify</a>`;
  } else {
    sFrame.src = '';
    if (spotifyLinkEl) spotifyLinkEl.innerHTML = `Music unavailable. <a target="_blank" href="https://open.spotify.com">Open Spotify</a>`;
  }
  if (yGuided) setTimeout(() => { enhanceYouTubeEmbeds(); }, 50);
}

/**
 * Normalizes YouTube URLs to embed format
 * - Converts youtu.be short links to embed URLs
 * - Converts youtube.com/watch links to embed URLs
 * - Preserves already-embed URLs
 */
function toYouTubeEmbed(url) {
  if (!url) return url;
  try {
    if (url.includes('youtube.com/embed/')) return url;
    if (url.includes('youtu.be/')) {
      const vidId = url.split('youtu.be/')[1].split('?')[0];
      return `https://www.youtube.com/embed/${vidId}`;
    }
    if (url.includes('youtube.com/watch?v=')) {
      const vidId = url.split('v=')[1].split('&')[0];
      return `https://www.youtube.com/embed/${vidId}`;
    }
  } catch (e) { }
  return url;
}

/**
 * Fetches YouTube oEmbed metadata for video titles and authors
 * - Best-effort enhancement (ignores CORS failures)
 * - Displays under embedded video for context
 */
async function enhanceYouTubeEmbeds(){
  const els = document.querySelectorAll('.media-embed[data-youtube]');
  for (const el of els){
    try{
      const raw = decodeURIComponent(el.getAttribute('data-youtube'));
      const oembedUrl = `https://www.youtube.com/oembed?url=${encodeURIComponent(raw)}&format=json`;
      const res = await fetch(oembedUrl);
      if (!res.ok) continue;
      const info = await res.json();
      const meta = el.querySelector('.small-meta');
      if (meta){
        meta.innerHTML = `<strong>${escapeHtml(info.title)}</strong><div class="muted">by ${escapeHtml(info.author_name)} — <a href="${raw}" target="_blank">Open in YouTube ↗</a></div>`;
      }
    }catch(err){ /* ignore network/CORS failures */ }
  }
}

/**
 * Escapes HTML special characters to prevent XSS
 * - Used when displaying user-provided or external content
 */
function escapeHtml(s){ 
  return String(s).replace(/[&<>\"']/g, c=>({
    '&':'&amp;',
    '<':'&lt;',
    '>':'&gt;',
    '"':'&quot;',
    "'":"&#39;"
  }[c])); 
}

/* =====================================================================
   ==================== CHAT-BASED ASSESSMENT ============================
   ===================================================================== */

const TOTAL_ASSESSMENT_QUESTIONS = 10, requiredMessages = 10;
let chatMessageCount = 0, assessmentQuestionsAnswered = 0;
const chatCountEl = document.getElementById('chatCount'), chatTargetEl = document.getElementById('chatTarget'), chatStatusEl = document.getElementById('chatStatus'),
      embeddedInput = document.getElementById('embeddedMessageInput'), embeddedSendBtn = document.getElementById('embeddedSendBtn'),
      selectedLanguageEl = document.getElementById('selectedLanguage'), confirmLanguageBtn = document.getElementById('confirmLanguage');

/**
 * 10-question psychology-based mental health assessment
 * - Covers stress level, anxiety, sleep, relationships, coping mechanisms
 * - Designed to be conversational and non-invasive
 * - Used to understand user's mental health baseline before session
 */
const ASSESSMENT_QUESTIONS = [
  "1/10: Can you describe your feeling right now?",
  "2/10: How are you feeling right now? Are you experiencing any anxiety or worry?",
  "3/10: Can you describe your emotional state at this moment? What's your main concern?",
  "4/10: How would you describe your current mental state? Any particular stressors affecting you?",
  "5/10: How have you been sleeping lately? Are you getting enough rest?",
  "6/10: Do you feel overwhelmed by daily tasks or responsibilities? Tell me more.",
  "7/10: Have you experienced any recent changes in your mood or energy levels?",
  "8/10: How are your relationships and social connections right now?",
  "9/10: Do you have healthy coping mechanisms or ways to manage stress?",
  "10/10: What would help you feel better or more balanced right now?"
];
chatTargetEl.innerText = TOTAL_ASSESSMENT_QUESTIONS;

/**
 * Initializes chat with first assessment question
 * - Clears default chat message
 * - Displays first question from assessment
 * - Sets up chat status message
 * - Called on page load
 */
function initializeChatWithAssessmentQuestions() {
  const chatBox = document.getElementById('embeddedChatMessages');
  chatBox.innerHTML = '';
  const firstQuestion = ASSESSMENT_QUESTIONS[0];
  const msg = document.createElement('div');
  msg.className = 'message bot';
  msg.innerHTML = `<div class="avatar bot">AI</div><div><div class="bubble">${escapeHtml(firstQuestion)}</div><div class="time">${new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'})}</div></div>`;
  chatBox.appendChild(msg);
  chatBox.scrollTop = chatBox.scrollHeight;
  if (chatStatusEl) chatStatusEl.innerText = '⭐ Please answer question 1 of ' + TOTAL_ASSESSMENT_QUESTIONS + ' to begin assessment.';
  assessmentQuestionsAnswered = 0;
}

/**
 * Adds message bubble to chat (user or bot)
 * - Creates message DOM element with avatar and timestamp
 * - Automatically scrolls chat to bottom
 */
function addEmbeddedMessage(role, text) {
  const box = document.getElementById('embeddedChatMessages');
  const msg = document.createElement('div');
  msg.className = `message ${role}`;
  msg.innerHTML = `<div class="avatar ${role}">${role === "user" ? "You" : "AI"}</div><div><div class="bubble">${escapeHtml(text)}</div><div class="time">${new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'})}</div></div>`;
  box.appendChild(msg);
  box.scrollTop = box.scrollHeight;
}

/**
 * Sends user message to backend for analysis
 * - Uses existing sessionId initialized at page load
 * - Sends text to /chat endpoint for sentiment/stress analysis
 * - Updates insights and progresses through assessment questions
 */
async function sendEmbeddedMessage() {
  const text = embeddedInput.value.trim();
  if (!text) return;
  
  if (!sessionId) {
    console.warn('[Chat] No session ID available');
    alert('Session not ready. Please wait.');
    return;
  }
  
  addEmbeddedMessage('user', text);
  embeddedInput.value = '';
  
  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, message: text })
    });
    
    if (!response.ok) {
      const error = await response.json();
      console.error('[Chat] Error:', error);
      addEmbeddedMessage('bot', 'Sorry, something went wrong. Please try again.');
      return;
    }
    
    const analysisResult = await response.json();
    addEmbeddedMessage('bot', analysisResult.reply || 'Thank you for sharing that.');
    
    try {
      updateEmbeddedInsights(analysisResult.probabilities || {});
      dataTracking.text = 100;
    } catch(e) {
      console.warn('[Insights] Error updating:', e);
    }
    
    assessmentQuestionsAnswered += 1;
    chatMessageCount = assessmentQuestionsAnswered;
    chatCountEl.innerText = chatMessageCount;
    
    // After 10 messages, enable language selection and check BP
    if (assessmentQuestionsAnswered >= TOTAL_ASSESSMENT_QUESTIONS) {
      console.log('[Assessment] All 10 questions completed - enabling controls');
      selectedLanguageEl.disabled = false;
      confirmLanguageBtn.disabled = false;
      languageSelectCard.style.opacity = 1;
      languageSelectCard.style.pointerEvents = 'auto';
      
      // Show BP card if user doesn't have existing readings
      try {
        const bpData = await fetch('/api/bp').then(r => r.json()).catch(() => []);
        const bpCard = document.getElementById('bpInputCard');
        if (Array.isArray(bpData) && bpData.length === 0) {
          bpCard.style.display = 'block';
          console.log('[Assessment] No BP readings found - showing BP input card');
        } else {
          bpCard.style.display = 'none';
          console.log('[Assessment] BP readings exist - hiding BP input card');
        }
      } catch (e) {
        console.warn('[Assessment] Could not check BP readings:', e);
      }
      
      chatStatusEl.innerHTML = '✅ <strong>Assessment Complete!</strong> Now select your language and start camera.';
    } else if (assessmentQuestionsAnswered < TOTAL_ASSESSMENT_QUESTIONS) {
      const nextQuestion = ASSESSMENT_QUESTIONS[assessmentQuestionsAnswered];
      addEmbeddedMessage('bot', nextQuestion);
      chatStatusEl.innerText = `Question ${assessmentQuestionsAnswered + 1} of ${TOTAL_ASSESSMENT_QUESTIONS}`;
    }
    
  } catch (err) {
    console.error('[Chat] Error:', err);
    addEmbeddedMessage('bot', 'Something went wrong. Please try again.');
  }
}

embeddedSendBtn.addEventListener('click', sendEmbeddedMessage);
embeddedInput.addEventListener('keypress', e => { if (e.key === 'Enter') sendEmbeddedMessage(); });

/**
 * Updates insights panel with sentiment analysis results
 * - Displays probabilities for different mental health states
 * - Color-codes for visual feedback (danger, warn, normal)
 * - Updates reliability tracking
 */
function updateEmbeddedInsights(data) {
  const box = document.getElementById('embeddedInsights');
  box.innerHTML = '';
  for (const [emotion, val] of Object.entries(data || {})) {
    let bgColor = '#ffffff';
    const k = String(emotion).toLowerCase();
    if (k.includes('suic')) bgColor = '#ffebee';
    else if (k.includes('depress')) bgColor = '#fff3e0';
    else if (k.includes('anxiety') || k.includes('stress')) bgColor = '#fce4ec';
    else if (k.includes('normal') || k.includes('good')) bgColor = '#e8f5e9';
    const card = document.createElement('div');
    card.className = `insight`;
    card.style.cssText = `padding:10px;border-radius:8px;border:1px solid var(--border);background:${bgColor}`;
    card.innerHTML = `<h4 style="margin:0 0 6px 0;color:var(--muted)">${escapeHtml(emotion)}</h4><div class="value" style="font-size:1.4rem;font-weight:800;color:var(--primary-dark)">${(Number(val) * 100).toFixed(1)}%</div>`;
    box.appendChild(card);
  }
  updateReliability();
}

/* =====================================================================
   ==================== BLOOD PRESSURE TRACKING =======================
   ===================================================================== */

const bpSystolic = document.getElementById('bpSystolic'),
      bpDiastolic = document.getElementById('bpDiastolic'),
      submitBpBtn = document.getElementById('submitBpBtn');
let bpSubmitted = false;

/**
 * Submits blood pressure reading during session
 * - Validates BP values (systolic 60-200, diastolic 40-130)
 * - Saves to facial session tracking (/api/facial/bp_reading)
 * - Also saves to persistent BP database (/api/bp)
 * - Updates UI to show confirmation and reading count
 */
submitBpBtn.addEventListener('click', async () => {
  const sys = parseInt(bpSystolic.value);
  const dia = parseInt(bpDiastolic.value);
  if (!sys || !dia || sys < 60 || sys > 200 || dia < 40 || dia > 130) {
    alert('Please enter valid BP values (Systolic: 60-200, Diastolic: 40-130)');
    return;
  }
  try {
    const faceRes = await fetch('/api/facial/bp_reading', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ systolic: sys, diastolic: dia, session_id: sessionId })
    });
    const faceData = await faceRes.json();
    if (!faceRes.ok) throw new Error(`Facial BP save failed: ${faceData.error || faceRes.statusText || 'Unknown error'}`);
    // Also save to blood pressure API for persistent storage
    const bpRes = await fetch('/api/bp', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ systolic: sys, diastolic: dia, notes: 'Recorded during facial expression session' })
    });
    if (!bpRes.ok) console.warn('BP API save failed but continuing:', await bpRes.json().catch(() => ({})));
    submitBpBtn.textContent = `✓ Recorded (${faceData.reading_count} total)`;
    submitBpBtn.style.background = '#4caf50';
    bpSubmitted = true;
    updateReliability();
  } catch (e) {
    console.error('BP submit error:', e);
    alert('Error: ' + e.message);
  }
});

/* =====================================================================
   ==================== RELIABILITY TRACKING =============================
   ===================================================================== */

/**
 * Tracks data availability from different modalities
 * - facial: from emotion detection confidence
 * - audio: from voice stress analysis
 * - text: from chat/assessment responses
 * - bp: from blood pressure readings
 */
let dataTracking = { facial: 0, audio: 0, text: 0, bp: 0 };

/**
 * Calculates and displays assessment reliability
 * - Based on completeness of data from multiple modalities
 * - Uses weighted formula: Facial 25%, Audio 20%, Text 30%, BP 25%
 * - Displays percentage and status message
 */
function updateReliability() {
  let count = 0;
  if (chatMessageCount >= requiredMessages) { dataTracking.text = 100; count++; }
  if (typeof audioInterval !== 'undefined' && audioInterval) { dataTracking.audio = 100; count++; }
  if (bpSubmitted) { dataTracking.bp = 100; count++; }
  if (chatMessageCount > 0) { dataTracking.facial = Math.min(100, chatMessageCount * 10); }
  // Weighted calculation: Facial 25%, Audio 20%, Text 30%, BP 25%
  const reliability = (dataTracking.facial * 0.25 + dataTracking.audio * 0.2 + dataTracking.text * 0.3 + dataTracking.bp * 0.25) / 100;
  const reliabilityPercent = Math.round(reliability * 100);
  document.getElementById('reliabilityScore').innerText = reliabilityPercent + '%';
  document.getElementById('reliabilityBar').style.width = reliabilityPercent + '%';
  let status = 'Collecting data...';
  if (reliabilityPercent >= 80) status = '✓ Highly Reliable';
  else if (reliabilityPercent >= 60) status = '✓ Good Reliability';
  else if (reliabilityPercent >= 40) status = '⚠ Fair - Add more data';
  else status = '⚠ Needs more data';
  document.getElementById('reliabilityStatus').innerText = status;
}

/* =====================================================================
   ==================== STRESS CALCULATION & DISPLAY ====================
   ===================================================================== */

/* =====================================================================
   ==================== PAGE INITIALIZATION =============================
   ===================================================================== */

/**
 * Periodically update reliability during active session
 * - Runs every 2 seconds to refresh reliability score
 * - Only updates if audio is active (session running)
 */
setInterval(() => { if (audioInterval) updateReliability(); }, 2000);

/**
 * Initialize page on load
 * - Create session for collecting all assessment data
 * - Initialize chat with first assessment question
 * - Disable language/BP controls until assessment complete
 */
(async () => {
  try {
    console.log('[Init] Initializing facial expression session...');
    const res = await fetch('/api/facial/session/init', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' }
    });
    
    if (!res.ok) {
      throw new Error('Failed to initialize session');
    }
    
    const data = await res.json();
    sessionId = data.session_id;
    sessionInitialized = true;
    console.log('[Init] ✓ Session created:', sessionId);
    
    // Initially disable language/BP selection
    selectedLanguageEl.disabled = true;
    confirmLanguageBtn.disabled = true;
    languageSelectCard.style.opacity = 0.5;
    languageSelectCard.style.pointerEvents = 'none';
    startBtn.disabled = true;
    
    // Hide BP card initially (will show after assessment if no BP records)
    document.getElementById('bpInputCard').style.display = 'none';
    
    // Initialize chat
    initializeChatWithAssessmentQuestions();
    
    console.log('[Init] ✓ Page ready for assessment');
  } catch (e) {
    console.error('[Init] Error:', e);
    alert('Failed to initialize. Please refresh the page.');
  }
})();
