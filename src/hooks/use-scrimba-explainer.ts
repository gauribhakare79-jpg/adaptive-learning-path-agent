import { useCallback, useEffect, useRef, useState } from 'react';

import {
  createScrimbaExplainer,
  getScrimbaExplainerStatus,
  ScrimbaExplainerResult,
} from '@/services/api';

type UseScrimbaExplainerOptions = {
  topicId: string;
  topicTitle: string;
  level?: string;
  onReady?: () => void;
};

const POLL_INTERVAL_MS = 3000;
const MAX_POLL_ATTEMPTS = 60;

/**
 * Manages asynchronous Scrimba Explain API video generation and status polling.
 */
export function useScrimbaExplainer({
  topicId,
  topicTitle,
  level = 'Beginner',
  onReady,
}: UseScrimbaExplainerOptions) {
  const [explainer, setExplainer] = useState<ScrimbaExplainerResult | null>(null);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const onReadyRef = useRef(onReady);
  onReadyRef.current = onReady;

  useEffect(() => {
    setExplainer(null);
    setStarting(false);
    setError(null);
  }, [topicId]);

  const generate = useCallback(
    async (customPrompt?: string) => {
      setStarting(true);
      setError(null);
      try {
        const res = await createScrimbaExplainer({
          topic_id: topicId,
          topic_title: topicTitle,
          prompt: customPrompt,
          level,
        });
        if (res.mode !== 'scrimba' || res.status === 'failed' || res.status === 'unconfigured') {
          setExplainer(null);
          setError(res.message || res.error || 'Could not generate Scrimba AI video.');
          return;
        }
        setExplainer(res);
        if (res.status === 'ready') {
          onReadyRef.current?.();
        }
      } catch (_err) {
        setError('Could not reach the backend server. Start FastAPI and try again.');
      } finally {
        setStarting(false);
      }
    },
    [topicId, topicTitle, level]
  );

  useEffect(() => {
    if (!explainer?.id || explainer.status !== 'generating') {
      return;
    }

    let cancelled = false;
    let attempts = 0;

    const timer = setInterval(async () => {
      attempts += 1;
      if (attempts > MAX_POLL_ATTEMPTS) {
        clearInterval(timer);
        if (!cancelled) {
          setError('Video generation timed out. Please try again.');
        }
        return;
      }

      try {
        const updated = await getScrimbaExplainerStatus(explainer.id as string);
        if (cancelled) return;
        if (updated.mode !== 'scrimba' || updated.status === 'failed') {
          clearInterval(timer);
          setExplainer(updated);
          setError(updated.message || updated.error || 'Scrimba video generation failed.');
          return;
        }
        setExplainer(updated);
        if (updated.status === 'ready') {
          clearInterval(timer);
          onReadyRef.current?.();
        }
      } catch (_err) {
        // Keep polling transiently in case of a single network hiccup
      }
    }, POLL_INTERVAL_MS);

    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [explainer?.id, explainer?.status]);

  const isGenerating = starting || explainer?.status === 'generating';
  const isReady = explainer?.status === 'ready' && Boolean(explainer.embed_url || explainer.url);

  return {
    explainer,
    starting,
    isGenerating,
    isReady,
    error,
    generate,
  };
}
