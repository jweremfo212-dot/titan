import type { Metadata, Viewport } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "TITAN — Personal Intelligence Workspace",
  description: "A refined personal intelligence workspace for research, reasoning and creative work.",
  manifest: "/manifest.webmanifest",
  icons: {
    icon: "/titan-icon.svg",
    shortcut: "/titan-icon.svg",
    apple: "/titan-icon.svg"
  }
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  viewportFit: "cover",
  themeColor: "#080b12"
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
