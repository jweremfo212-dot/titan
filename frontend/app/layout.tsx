import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "TITAN — Personal Intelligence Workspace",
  description: "A refined personal intelligence workspace for research, reasoning and creative work."
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
