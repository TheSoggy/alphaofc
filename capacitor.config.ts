import type { CapacitorConfig } from '@capacitor/cli';

const config: CapacitorConfig = {
  appId: 'com.ofcpoker.alphaofc',
  appName: 'AlphaOFC',
  webDir: 'dist',
  backgroundColor: '#13161c',
  android: {
    allowMixedContent: false,
  },
};

export default config;
