import React from 'react';
import {
  ActivityIndicator,
  Linking,
  Platform,
  Pressable,
  StyleSheet,
  Text,
  View,
} from 'react-native';

import { BorderRadius, Shadows, Spacing, Typography } from '@/constants/theme';
import { useTheme } from '@/hooks/use-theme';
import { ScrimbaExplainerResult } from '@/services/api';

type Props = {
  topicTitle: string;
  explainer: ScrimbaExplainerResult | null;
  isGenerating: boolean;
  isReady: boolean;
  error: string | null;
  onGenerate: () => void;
};

/**
 * Renders the Scrimba AI Video Explainer status, embedded web player, or mobile launch link.
 */
export function ScrimbaVideoBox({
  topicTitle,
  explainer,
  isGenerating,
  isReady,
  error,
  onGenerate,
}: Props) {
  const theme = useTheme();
  const targetUrl = explainer?.url || explainer?.embed_url || '';

  const openExternal = () => {
    if (targetUrl) {
      Linking.openURL(targetUrl).catch(() => {});
    }
  };

  return (
    <View style={[styles.card, { backgroundColor: '#0B0F19', borderColor: theme.cardBorder }]}>
      <View style={styles.headerRow}>
        <View style={styles.pill}>
          <Text style={styles.pillText}>SCRIMBA AI VIDEO</Text>
        </View>
        <Text style={styles.statusText}>
          {isReady
            ? explainer?.duration_ms
              ? `${Math.max(1, Math.round(explainer.duration_ms / 60000))} min · Ready`
              : 'Ready'
            : isGenerating
              ? 'Generating...'
              : 'On-demand'}
        </Text>
      </View>

      {isReady && explainer?.embed_url ? (
        <View style={styles.playerWrap}>
          {Platform.OS === 'web' ? (
            React.createElement('iframe' as any, {
              src: explainer.embed_url,
              title: explainer.title || `${topicTitle} AI Explainer`,
              allow: 'autoplay; fullscreen',
              allowFullScreen: true,
              style: {
                width: '100%',
                aspectRatio: '16 / 9',
                border: 0,
                borderRadius: 12,
                backgroundColor: '#000',
              },
            })
          ) : (
            <Pressable
              onPress={openExternal}
              style={[styles.primaryBtn, { backgroundColor: theme.primary }]}
              accessibilityRole="link"
              accessibilityLabel="Watch AI Video on Scrimba">
              <Text style={styles.primaryBtnText}>▶ Watch AI Video on Scrimba</Text>
            </Pressable>
          )}

          <View style={styles.footerRow}>
            <Text style={styles.readyTitle} numberOfLines={2}>
              {explainer.title || `${topicTitle} — Visual AI Explanation`}
            </Text>
            {targetUrl ? (
              <Pressable onPress={openExternal} style={styles.linkBtn} accessibilityRole="link">
                <Text style={[styles.linkBtnText, { color: theme.primaryLight }]}>↗ Open on Scrimba</Text>
              </Pressable>
            ) : null}
          </View>
        </View>
      ) : (
        <View style={styles.centerBox}>
          {isGenerating ? (
            <>
              <ActivityIndicator size="large" color={theme.primary} />
              <Text style={styles.titleText}>Generating AI Video for {topicTitle}</Text>
              <Text style={styles.subtitleText}>
                Scrimba is synthesizing slides and voice narration. This usually takes 15–45 seconds...
              </Text>
            </>
          ) : (
            <>
              <Text style={styles.titleText}>AI Video Explanation: {topicTitle}</Text>
              <Text style={styles.subtitleText}>
                Generate a narrated visual explainer video tailored to your level using Scrimba.
              </Text>
              {error ? <Text style={styles.errorText}>{error}</Text> : null}
              <Pressable
                onPress={onGenerate}
                style={({ pressed }) => [
                  styles.primaryBtn,
                  { backgroundColor: theme.primary, opacity: pressed ? 0.9 : 1 },
                ]}
                accessibilityRole="button"
                accessibilityLabel="Generate AI Video with Scrimba">
                <Text style={styles.primaryBtnText}>
                  {error ? '🔄 Retry AI Video' : '🎬 Generate AI Video (Scrimba)'}
                </Text>
              </Pressable>
            </>
          )}
        </View>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    borderRadius: BorderRadius.card,
    borderWidth: 1,
    padding: Spacing.three,
    marginBottom: Spacing.three,
    gap: Spacing.three,
    ...Shadows.card,
  },
  headerRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  pill: {
    backgroundColor: 'rgba(20, 184, 166, 0.2)',
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 999,
  },
  pillText: {
    color: '#5EEAD4',
    fontSize: 12,
    fontWeight: '800',
    letterSpacing: 0.6,
  },
  statusText: {
    color: '#94A3B8',
    fontSize: 13,
    fontWeight: '600',
  },
  playerWrap: {
    gap: Spacing.two,
  },
  footerRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    gap: Spacing.two,
  },
  readyTitle: {
    ...Typography.body,
    color: '#F8FAFC',
    fontWeight: '700',
    flex: 1,
  },
  linkBtn: {
    paddingVertical: 6,
    paddingHorizontal: 10,
  },
  linkBtnText: {
    fontSize: 14,
    fontWeight: '700',
  },
  centerBox: {
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: Spacing.four,
    paddingHorizontal: Spacing.three,
    gap: Spacing.two,
  },
  titleText: {
    ...Typography.h3,
    color: '#FFFFFF',
    textAlign: 'center',
  },
  subtitleText: {
    fontSize: 15,
    lineHeight: 22,
    color: '#CBD5E1',
    textAlign: 'center',
  },
  errorText: {
    fontSize: 14,
    lineHeight: 20,
    color: '#FCA5A5',
    textAlign: 'center',
  },
  primaryBtn: {
    paddingHorizontal: Spacing.four,
    paddingVertical: 14,
    borderRadius: BorderRadius.md,
    alignItems: 'center',
    marginTop: Spacing.one,
  },
  primaryBtnText: {
    color: '#FFFFFF',
    fontSize: 16,
    fontWeight: '700',
  },
});
