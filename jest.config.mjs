export default {
  clearMocks: true,
  collectCoverage: false,
  collectCoverageFrom: ["app/static/widget.js"],
  coverageProvider: "v8",
  coverageThreshold: {
    "./app/static/widget.js": {
      branches: 80,
      functions: 85,
      lines: 85,
      statements: 85,
    },
  },
  testEnvironment: "jsdom",
  testMatch: ["<rootDir>/tests/**/*.test.js"],
  transform: {},
};
