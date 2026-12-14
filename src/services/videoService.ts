import { createScrimbaExplainer, getScrimbaExplainerStatus } from '@/services/api';
import { VideoResource, VideoResourceStatus } from '@/types/learning';

export interface IVideoService {
  getVideo(topicId: string): Promise<VideoResource | null>;
  generateVideo(topicId: string, topicTitle?: string, level?: string): Promise<VideoResource>;
  getVideoStatus(videoId: string): Promise<VideoResourceStatus>;
}

/**
 * Scrimba Explain Video Service (with graceful offline fallback).
 * Calls the backend /api/v1/videos/explain endpoints so SCRIMBA_API_KEY stays on the server.
 */
class ScrimbaVideoService implements IVideoService {
  private cache: Map<string, VideoResource> = new Map();

  async getVideo(topicId: string): Promise<VideoResource | null> {
    return this.cache.get(topicId) ?? null;
  }

  async generateVideo(
    topicId: string,
    topicTitle?: string,
    level = 'Beginner'
  ): Promise<VideoResource> {
    try {
      const res = await createScrimbaExplainer({
        topic_id: topicId,
        topic_title: topicTitle || topicId,
        level,
      });
      if (res.mode === 'scrimba' && res.id) {
        const video: VideoResource = {
          id: res.id,
          topicId,
          title: res.title || topicTitle || 'AI Visual Explanation',
          description: 'AI-narrated visual explanation generated via Scrimba',
          duration: res.duration_ms ? `${Math.max(1, Math.round(res.duration_ms / 60000))} min` : '3 min',
          source: 'ai_generated',
          status: res.status === 'ready' ? 'available' : res.status === 'failed' ? 'failed' : 'generating',
          videoUrl: res.embed_url || res.url || undefined,
        };
        this.cache.set(topicId, video);
        return video;
      }
    } catch (_err) {
      // Fall back to mock video resource when backend is offline
    }

    const fallback: VideoResource = {
      id: `vid-${topicId}-${Date.now()}`,
      topicId,
      title: topicTitle || 'AI Visual Explanation',
      description: 'Dynamic explanation visualised for your skill level',
      duration: '3 min',
      source: 'ai_generated',
      status: 'available',
      videoUrl: `mock://video/ai-explainer/${topicId}.mp4`,
    };
    this.cache.set(topicId, fallback);
    return fallback;
  }

  async getVideoStatus(videoId: string): Promise<VideoResourceStatus> {
    if (videoId.startsWith('vid-')) {
      return 'available';
    }
    try {
      const res = await getScrimbaExplainerStatus(videoId);
      if (res.status === 'ready') return 'available';
      if (res.status === 'failed' || res.status === 'unconfigured') return 'failed';
      return 'generating';
    } catch (_err) {
      return 'failed';
    }
  }
}

export const videoService: IVideoService = new ScrimbaVideoService();
