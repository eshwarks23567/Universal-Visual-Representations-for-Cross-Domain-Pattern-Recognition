import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  async rewrites() {
    const backendBase = process.env.BACKEND_URL || "http://localhost:8000";
    return [
      {
        source: "/api/v1/inference/:path*",
        destination: `${backendBase}/api/v1/inference/:path*`,
      },
    ];
  },
};

export default nextConfig;
