import React, { useState, useEffect, useRef, useCallback } from 'react';
import * as tf from '@tensorflow/tfjs';
import { FilesetResolver, HandLandmarker } from '@mediapipe/tasks-vision';
import { extractFeatures, CLASS_LABELS } from '../featureUtils';
import { loadISLModel } from '../modelBuilder';

const CONFIDENCE_THRESHOLD = 55;
const EMA_ALPHA = 0.45;
const STABLE_THRESHOLD = 3;
const NUM_CLASSES = CLASS_LABELS.length;

// MediaPipe hand landmark connections for drawing
const HAND_CONNECTIONS = [
    [0, 1], [1, 2], [2, 3], [3, 4],
    [0, 5], [5, 6], [6, 7], [7, 8],
    [5, 9], [9, 10], [10, 11], [11, 12],
    [9, 13], [13, 14], [14, 15], [15, 16],
    [13, 17], [17, 18], [18, 19], [19, 20], [0, 17],
];

const Recognizer = () => {
    const [prediction, setPrediction] = useState({ label: null, confidence: null });
    const [sentence, setSentence] = useState('');
    const [isRunning, setIsRunning] = useState(false);
    const [status, setStatus] = useState('Click "Start Camera" to begin');
    const [modelLoaded, setModelLoaded] = useState(false);

    const videoRef = useRef(null);
    const canvasRef = useRef(null);
    const modelRef = useRef(null);
    const handLandmarkerRef = useRef(null);
    const smoothProbsRef = useRef(new Float32Array(NUM_CLASSES));
    const lastLabelRef = useRef(null);
    const stableCountRef = useRef(0);
    const animFrameRef = useRef(null);
    const streamRef = useRef(null);

    // ── Load TF.js model + MediaPipe HandLandmarker on mount ──
    useEffect(() => {
        let cancelled = false;

        async function loadModels() {
            setStatus('Loading AI models...');

            try {
                // Load TF.js model (custom builder + weights)
                const tfjsModel = await loadISLModel('/tfjs_model/weights_manifest.json');
                if (cancelled) return;
                modelRef.current = tfjsModel;
                console.log('TF.js model loaded', tfjsModel.inputs[0].shape);

                // Load MediaPipe HandLandmarker
                const vision = await FilesetResolver.forVisionTasks(
                    'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm'
                );
                if (cancelled) return;

                const handLandmarker = await HandLandmarker.createFromOptions(vision, {
                    baseOptions: {
                        modelAssetPath: 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task',
                        delegate: 'GPU',
                    },
                    runningMode: 'VIDEO',
                    numHands: 2,
                    minHandDetectionConfidence: 0.5,
                    minHandPresenceConfidence: 0.5,
                    minTrackingConfidence: 0.5,
                });
                if (cancelled) return;
                handLandmarkerRef.current = handLandmarker;

                setModelLoaded(true);
                setStatus('Models loaded! Click "Start Camera" to begin.');
                console.log('MediaPipe HandLandmarker loaded');
            } catch (err) {
                console.error('Model loading error:', err);
                setStatus(`Error loading models: ${err.message}`);
            }
        }

        loadModels();
        return () => { cancelled = true; };
    }, []);

    // ── Draw hand landmarks on canvas ──
    const drawLandmarks = useCallback((landmarks, ctx, w, h) => {
        for (const hand of landmarks) {
            const pts = hand.map(lm => [lm.x * w, lm.y * h]);

            // Draw connections
            ctx.strokeStyle = '#00FFFF';
            ctx.lineWidth = 2;
            for (const [a, b] of HAND_CONNECTIONS) {
                ctx.beginPath();
                ctx.moveTo(pts[a][0], pts[a][1]);
                ctx.lineTo(pts[b][0], pts[b][1]);
                ctx.stroke();
            }

            // Draw joints
            ctx.fillStyle = '#FF0080';
            for (const [x, y] of pts) {
                ctx.beginPath();
                ctx.arc(x, y, 4, 0, 2 * Math.PI);
                ctx.fill();
            }
        }
    }, []);

    // ── Main detection loop ──
    const detectLoop = useCallback(() => {
        const video = videoRef.current;
        const canvas = canvasRef.current;
        const model = modelRef.current;
        const handLandmarker = handLandmarkerRef.current;

        if (!video || !canvas || !model || !handLandmarker || video.readyState < 2) {
            animFrameRef.current = requestAnimationFrame(detectLoop);
            return;
        }

        const ctx = canvas.getContext('2d');
        const w = video.videoWidth;
        const h = video.videoHeight;
        canvas.width = w;
        canvas.height = h;

        // Draw video frame
        ctx.drawImage(video, 0, 0, w, h);

        // Detect hands
        const result = handLandmarker.detectForVideo(video, performance.now());

        if (result.landmarks && result.landmarks.length > 0) {
            // Draw landmarks
            drawLandmarks(result.landmarks, ctx, w, h);

            // Extract features and predict
            const vec = extractFeatures(result.landmarks);
            if (vec) {
                const inputTensor = tf.tensor2d([vec], [1, vec.length]);
                const rawProbs = model.predict(inputTensor).dataSync();
                inputTensor.dispose();

                // EMA smoothing
                const smoothProbs = smoothProbsRef.current;
                for (let i = 0; i < NUM_CLASSES; i++) {
                    smoothProbs[i] = EMA_ALPHA * rawProbs[i] + (1 - EMA_ALPHA) * smoothProbs[i];
                }

                let maxIdx = 0;
                for (let i = 1; i < NUM_CLASSES; i++) {
                    if (smoothProbs[i] > smoothProbs[maxIdx]) maxIdx = i;
                }
                const conf = smoothProbs[maxIdx] * 100;

                if (conf >= CONFIDENCE_THRESHOLD) {
                    const label = CLASS_LABELS[maxIdx];
                    setPrediction({ label, confidence: Math.round(conf * 10) / 10 });

                    // Sentence accumulation
                    if (label === lastLabelRef.current) {
                        stableCountRef.current += 1;
                    } else {
                        stableCountRef.current = 1;
                        lastLabelRef.current = label;
                    }
                    if (stableCountRef.current === STABLE_THRESHOLD) {
                        setSentence(prev => prev + label);
                    }
                } else {
                    setPrediction({ label: null, confidence: null });
                    stableCountRef.current = 0;
                    lastLabelRef.current = null;
                }
            }
        } else {
            // No hand detected — reset
            smoothProbsRef.current.fill(0);
            setPrediction({ label: null, confidence: null });
            stableCountRef.current = 0;
            lastLabelRef.current = null;
        }

        animFrameRef.current = requestAnimationFrame(detectLoop);
    }, [drawLandmarks]);

    // ── Start / Stop camera ──
    const startCamera = useCallback(async () => {
        try {
            setStatus('Starting camera...');
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
            });
            streamRef.current = stream;
            videoRef.current.srcObject = stream;
            await videoRef.current.play();
            setIsRunning(true);
            setStatus('Recognising...');
            smoothProbsRef.current.fill(0);
            detectLoop();
        } catch (err) {
            console.error('Camera error:', err);
            setStatus(`Camera error: ${err.message}`);
        }
    }, [detectLoop]);

    const stopCamera = useCallback(() => {
        if (animFrameRef.current) {
            cancelAnimationFrame(animFrameRef.current);
            animFrameRef.current = null;
        }
        if (streamRef.current) {
            streamRef.current.getTracks().forEach(t => t.stop());
            streamRef.current = null;
        }
        setIsRunning(false);
        setPrediction({ label: null, confidence: null });
        smoothProbsRef.current.fill(0);
        setStatus('Camera stopped.');
    }, []);

    // Cleanup on unmount
    useEffect(() => () => stopCamera(), [stopCamera]);

    const handleClear = () => {
        setSentence('');
        stableCountRef.current = 0;
        lastLabelRef.current = null;
    };
    const handleCopy = () => navigator.clipboard.writeText(sentence);
    const addSpace = () => setSentence(prev => prev + ' ');
    const handleBackspace = () => setSentence(prev => prev.slice(0, -1));

    return (
        <section id="translator" className="py-12 px-6 lg:px-12 w-full max-w-6xl mx-auto">
            <div className="bg-white rounded-3xl shadow-xl shadow-blue-900/5 border border-indigo-50 overflow-hidden">

                {/* Two-column layout: Video | Prediction */}
                <div className="grid grid-cols-1 lg:grid-cols-5 gap-0">

                    {/* Webcam Feed — takes 3/5 */}
                    <div className="lg:col-span-3 relative bg-gray-900 min-h-[380px] flex items-center justify-center">
                        {/* Status badge */}
                        <div className={`absolute top-4 left-4 z-10 flex items-center gap-2 px-3 py-1.5 rounded-full text-xs font-semibold backdrop-blur-md ${isRunning ? 'bg-green-500/20 text-green-300 border border-green-500/30' : 'bg-amber-500/20 text-amber-300 border border-amber-500/30'}`}>
                            <span className={`w-2 h-2 rounded-full ${isRunning ? 'bg-green-400 animate-pulse' : 'bg-amber-400'}`}></span>
                            {isRunning ? 'Live' : 'Standby'}
                        </div>

                        {/* Start/Stop button */}
                        <div className="absolute top-4 right-4 z-10">
                            <button
                                onClick={isRunning ? stopCamera : startCamera}
                                disabled={!modelLoaded}
                                className={`px-4 py-2 rounded-xl text-xs font-bold shadow-lg transition-all duration-300 ${isRunning
                                    ? 'bg-red-500 hover:bg-red-600 text-white'
                                    : 'bg-green-500 hover:bg-green-600 text-white disabled:bg-gray-600 disabled:cursor-not-allowed'
                                    }`}
                            >
                                {isRunning ? '■ Stop' : '▶ Start Camera'}
                            </button>
                        </div>

                        {/* Hidden video element + canvas overlay */}
                        <video ref={videoRef} className="hidden" playsInline muted />
                        <canvas
                            ref={canvasRef}
                            className={`w-full h-full object-cover ${isRunning ? '' : 'hidden'}`}
                            style={{ transform: 'scaleX(-1)' }}
                        />

                        {!isRunning && (
                            <div className="absolute inset-0 flex flex-col items-center justify-center text-gray-400 gap-3">
                                <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={1.5} stroke="currentColor" className="w-16 h-16 opacity-40">
                                    <path strokeLinecap="round" d="M15.75 10.5l4.72-4.72a.75.75 0 011.28.53v11.38a.75.75 0 01-1.28.53l-4.72-4.72M4.5 18.75h9a2.25 2.25 0 002.25-2.25v-9a2.25 2.25 0 00-2.25-2.25h-9A2.25 2.25 0 002.25 7.5v9a2.25 2.25 0 002.25 2.25z" />
                                </svg>
                                <p className="text-sm font-medium">{status}</p>
                                {!modelLoaded && (
                                    <div className="flex items-center gap-2 text-xs text-gray-500">
                                        <svg className="animate-spin w-4 h-4" xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24">
                                            <circle className="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" strokeWidth="4"></circle>
                                            <path className="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4z"></path>
                                        </svg>
                                        Loading AI models...
                                    </div>
                                )}
                            </div>
                        )}
                    </div>

                    {/* Prediction Panel — takes 2/5 */}
                    <div className="lg:col-span-2 p-8 flex flex-col items-center justify-center bg-gradient-to-br from-slate-50 to-white border-l border-gray-100">
                        <p className="text-xs uppercase tracking-widest text-gray-400 font-semibold mb-4">Detected Sign</p>

                        {prediction.label ? (
                            <div className="text-center animate-in">
                                <div className="w-28 h-28 mx-auto rounded-2xl bg-gradient-to-br from-primary to-blue-600 shadow-xl shadow-primary/30 flex items-center justify-center mb-5 transition-transform duration-300 hover:scale-110">
                                    <span className="text-6xl font-black text-white">{prediction.label}</span>
                                </div>
                                <p className="text-sm text-gray-500 font-medium">
                                    Confidence: <span className="text-primary font-bold">{prediction.confidence?.toFixed(1)}%</span>
                                </p>
                            </div>
                        ) : (
                            <div className="text-center text-gray-300">
                                <div className="w-28 h-28 mx-auto rounded-2xl bg-gray-100 border-2 border-dashed border-gray-200 flex items-center justify-center mb-5">
                                    <svg xmlns="http://www.w3.org/2000/svg" fill="none" viewBox="0 0 24 24" strokeWidth={1} stroke="currentColor" className="w-12 h-12 text-gray-300">
                                        <path strokeLinecap="round" strokeLinejoin="round" d="M9.879 7.519c1.171-1.025 3.071-1.025 4.242 0 1.172 1.025 1.172 2.687 0 3.712-.203.179-.43.326-.67.442-.745.361-1.45.999-1.45 1.827v.75M21 12a9 9 0 11-18 0 9 9 0 0118 0zm-9 5.25h.008v.008H12v-.008z" />
                                    </svg>
                                </div>
                                <p className="text-sm text-gray-400">Show a hand sign to the camera</p>
                            </div>
                        )}
                    </div>
                </div>

                {/* Sentence Builder */}
                <div className="p-6 md:p-8 border-t border-gray-100 bg-white">
                    <div className="flex items-center justify-between mb-3">
                        <h3 className="text-sm font-semibold text-gray-700">Recognised Text</h3>
                        <div className="flex gap-2">
                            <button onClick={addSpace} className="px-3 py-1.5 text-xs bg-gray-100 hover:bg-gray-200 text-gray-600 rounded-lg font-medium transition-colors" title="Add space">
                                Space
                            </button>
                            <button onClick={handleBackspace} className="px-3 py-1.5 text-xs bg-gray-100 hover:bg-gray-200 text-gray-600 rounded-lg font-medium transition-colors" title="Backspace">
                                ⌫
                            </button>
                            <button onClick={handleCopy} disabled={!sentence} className="px-3 py-1.5 text-xs bg-primary/10 hover:bg-primary/20 text-primary rounded-lg font-medium transition-colors disabled:opacity-40">
                                Copy
                            </button>
                            <button onClick={handleClear} disabled={!sentence} className="px-3 py-1.5 text-xs bg-red-50 hover:bg-red-100 text-red-500 rounded-lg font-medium transition-colors disabled:opacity-40">
                                Clear
                            </button>
                        </div>
                    </div>
                    <div className="w-full min-h-[56px] bg-gray-50 rounded-2xl p-4 border-2 border-transparent focus-within:border-primary/20 text-2xl font-mono tracking-widest text-dark break-all">
                        {sentence || <span className="text-gray-300 text-lg font-sans tracking-normal">Letters will appear here as you sign...</span>}
                    </div>
                </div>
            </div>
        </section>
    );
};

export default Recognizer;
