import type { CapacitorConfig } from "@capacitor/cli";

const config: CapacitorConfig = {
  appId: "com.titan.assistant",
  appName: "TITAN",
  webDir: "out",
  bundledWebRuntime: false,
  android: {
    allowMixedContent: false
  }
};

export default config;
