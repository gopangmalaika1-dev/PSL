
/* =========================================
   PSL TRANSLATOR - COMPLETE SCRIPT
========================================= */

// HTML elements
const camera = document.getElementById("camera");
const canvas = document.getElementById("output");
const ctx = canvas.getContext("2d");

const startBtn = document.getElementById("startBtn");
const stopBtn = document.getElementById("stopBtn");
const speakBtn = document.getElementById("speakBtn");

const statusText = document.getElementById("status");
const resultText = document.getElementById("result");

const enterBtn = document.getElementById("enterBtn");
const enterBtnBottom = document.getElementById("enterBtnBottom");

// Sentence Builder elements
const sentenceOutput = document.getElementById("sentenceOutput");
const undoWordBtn = document.getElementById("undoWordBtn");
const clearSentenceBtn = document.getElementById("clearSentenceBtn");
const speakSentenceBtn = document.getElementById("speakSentenceBtn");

// Application variables
let cameraStream = null;
let animationFrame = null;
let lastPredictionTime = 0;
let isRunning = false;
let isPredicting = false;

const API_URL = "http://127.0.0.1:5000/predict";

// Sentence Builder variables
let sentenceWords = [];
let candidateWord = "";
let candidateCount = 0;
let lastAddedWord = "";
let lastHandSeenTime = 0;


/* =========================================
   SENTENCE BUILDER
========================================= */

function updateSentence() {

    if (!sentenceOutput) return;

    if (sentenceWords.length === 0) {
        sentenceOutput.textContent = "Your sentence will appear here...";
    } else {
        sentenceOutput.textContent = sentenceWords.join(" ") + ".";
    }
}


function addWordToSentence(word) {

    const cleanWord = String(word).trim();

    if (!cleanWord || cleanWord === "Waiting for gesture...") {
        return;
    }

    // Prevent the same gesture from being added repeatedly
    if (cleanWord.toLowerCase() === lastAddedWord.toLowerCase()) {
        return;
    }

    sentenceWords.push(cleanWord);
    lastAddedWord = cleanWord;

    updateSentence();

    console.log("Sentence:", sentenceWords.join(" "));
}


// Undo last word
undoWordBtn?.addEventListener("click", () => {

    if (sentenceWords.length === 0) return;

    sentenceWords.pop();

    updateSentence();

});


// Clear complete sentence
clearSentenceBtn?.addEventListener("click", () => {

    sentenceWords = [];

    updateSentence();

});


// Speak complete sentence
speakSentenceBtn?.addEventListener("click", () => {

    if (sentenceWords.length === 0) {
        alert("Please recognize some words first.");
        return;
    }

    const completeSentence = sentenceWords.join(" ");

    window.speechSynthesis.cancel();

    const speech = new SpeechSynthesisUtterance(completeSentence);

    speech.lang = "ur-PK";
    speech.rate = 0.9;

    window.speechSynthesis.speak(speech);

});


/* =========================================
   ENTER APPLICATION
========================================= */

function enterTranslator() {

    document.getElementById("welcomePage").style.display = "none";
    document.getElementById("appPage").style.display = "block";

    window.scrollTo(0, 0);
}

enterBtn?.addEventListener("click", enterTranslator);
enterBtnBottom?.addEventListener("click", enterTranslator);


/* =========================================
   MEDIAPIPE HAND DETECTION
========================================= */

const hands = new Hands({
    locateFile: (file) => {
        return `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`;
    }
});

hands.setOptions({
    maxNumHands: 2,
    modelComplexity: 0,
    minDetectionConfidence: 0.6,
    minTrackingConfidence: 0.5
});


/* =========================================
   DRAW HAND LANDMARKS
========================================= */

hands.onResults((results) => {

    if (!isRunning) return;

    canvas.width = camera.videoWidth;
    canvas.height = camera.videoHeight;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (results.multiHandLandmarks &&
        results.multiHandLandmarks.length > 0) {

        lastHandSeenTime = Date.now();

        for (const landmarks of results.multiHandLandmarks) {

            drawConnectors(
                ctx,
                landmarks,
                HAND_CONNECTIONS,
                { color: "#00FF88", lineWidth: 3 }
            );

            drawLandmarks(
                ctx,
                landmarks,
                { color: "#FF3333", lineWidth: 1, radius: 3 }
            );
        }

        statusText.textContent = "Hand detected";

        const now = Date.now();

        if (now - lastPredictionTime >= 500 && !isPredicting) {

            lastPredictionTime = now;

            const features = prepareFeatures(
                results.multiHandLandmarks,
                results.multiHandedness
            );

            sendPrediction(features);
        }

    } else {

        statusText.textContent = "Show your hand to the camera";

        // Reset gesture lock after the hand has been absent
        if (Date.now() - lastHandSeenTime > 1000) {

            lastAddedWord = "";
            candidateWord = "";
            candidateCount = 0;
        }
    }
});


/* =========================================
   EXTRACT HAND LANDMARK FEATURES
   42 FEATURES PER HAND
========================================= */

function getHandFeatures(landmarks) {

    if (!landmarks || landmarks.length !== 21) {
        return new Array(42).fill(0);
    }

    const wristX = landmarks[0].x * camera.videoWidth;
    const wristY = landmarks[0].y * camera.videoHeight;

    let features = [];

    for (let i = 0; i < 21; i++) {

        const x = landmarks[i].x * camera.videoWidth;
        const y = landmarks[i].y * camera.videoHeight;

        features.push(x - wristX);
        features.push(y - wristY);
    }

    const maxValue = Math.max(
        ...features.map(value => Math.abs(value)),
        0.0001
    );

    features = features.map(value => value / maxValue);

    return features;
}


/* =========================================
   PREPARE 84 FEATURES
   LEFT HAND + RIGHT HAND
========================================= */

function prepareFeatures(allLandmarks, handedness) {

    let leftHand = new Array(42).fill(0);
    let rightHand = new Array(42).fill(0);

    for (let i = 0; i < allLandmarks.length; i++) {

        const features = getHandFeatures(allLandmarks[i]);

        const label = handedness[i]?.label;

        // MediaPipe selfie-camera handedness mapping
        if (label === "Left") {
            rightHand = features;
        } else {
            leftHand = features;
        }
    }

    return [...leftHand, ...rightHand];
}


/* =========================================
   SEND FEATURES TO FLASK MODEL
========================================= */

async function sendPrediction(features) {

    if (isPredicting) return;

    isPredicting = true;

    try {

        const response = await fetch(API_URL, {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                features: features
            })

        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Prediction failed");
        }

        const prediction = String(data.prediction).trim();

        resultText.textContent = prediction;

        console.log("Recognized Sign:", prediction);

        // Build sentence only from stable predictions
        if (isRunning && Date.now() - lastHandSeenTime < 1000) {

            if (prediction.toLowerCase() === candidateWord.toLowerCase()) {
                candidateCount++;
            } else {
                candidateWord = prediction;
                candidateCount = 1;
            }

            // Add after 3 consecutive matching predictions
            if (candidateCount >= 3) {

                addWordToSentence(candidateWord);

                candidateCount = 0;
            }
        }

    } catch (error) {

        console.error("Prediction Error:", error);

        statusText.textContent = "Unable to connect to ML server";

    } finally {

        isPredicting = false;
    }
}


/* =========================================
   CAMERA PROCESSING
========================================= */

async function processFrame() {

    if (!isRunning) return;

    if (camera.readyState >= 2) {

        try {
            await hands.send({ image: camera });
        } catch (error) {
            console.error("Hand detection error:", error);
        }
    }

    if (isRunning) {
        animationFrame = requestAnimationFrame(processFrame);
    }
}


/* =========================================
   START CAMERA
========================================= */

startBtn.addEventListener("click", async () => {

    if (isRunning) return;

    try {

        statusText.textContent = "Starting camera...";

        cameraStream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: 640,
                height: 480,
                facingMode: "user"
            },
            audio: false
        });

        camera.srcObject = cameraStream;

        await camera.play();

        isRunning = true;

        lastAddedWord = "";
        candidateWord = "";
        candidateCount = 0;
        lastHandSeenTime = 0;

        resultText.textContent = "Waiting for gesture...";

        statusText.textContent = "Camera started. Show your hand.";

        processFrame();

    } catch (error) {

        console.error("Camera Error:", error);

        statusText.textContent = "Camera could not start. Check permissions.";

    }
});


/* =========================================
   STOP CAMERA
========================================= */

stopBtn.addEventListener("click", () => {

    isRunning = false;

    if (animationFrame) {
        cancelAnimationFrame(animationFrame);
        animationFrame = null;
    }

    if (cameraStream) {

        cameraStream.getTracks().forEach(track => {
            track.stop();
        });

        cameraStream = null;
    }

    camera.srcObject = null;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    statusText.textContent = "Camera is stopped";

    resultText.textContent = "Waiting for gesture...";

    lastAddedWord = "";
    candidateWord = "";
    candidateCount = 0;

});


/* =========================================
   TEXT TO SPEECH - INDIVIDUAL WORD
========================================= */

speakBtn.addEventListener("click", () => {

    const text = resultText.textContent.trim();

    if (!text || text === "Waiting for gesture...") {
        alert("Please show a sign first.");
        return;
    }

    window.speechSynthesis.cancel();

    const speech = new SpeechSynthesisUtterance(text);

    speech.lang = "ur-PK";
    speech.rate = 0.9;

    window.speechSynthesis.speak(speech);

});


/* =========================================
   PAGE LOAD
========================================= */

updateSentence();

console.log("PSL Translator loaded successfully!");
