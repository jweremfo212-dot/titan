import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Titan — Personal AI Assistant",
  description: "A personal AI workspace for thinking, research, and getting things done."
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
