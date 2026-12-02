import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";

import Login from "./pages/Login";
import Signup from "./pages/Signup";
import Dashboard from "./pages/Dashboard";
import EEGUpload from "./pages/EEGUpload";
import Results from "./pages/Results";

import Avatar from "./pages/Avatar";
import Voice from "./pages/Voice";
import Wheelchair from "./pages/Wheelchair";
import Visual from "./pages/Visual";
import PredictionDashboard from "./pages/PredictionDashboard";
import { hasDemoSession } from "./utils/demoSession";

function RequireDemoSession({ children }) {
  if (!hasDemoSession()) {
    return <Navigate to="/login" replace />;
  }
  return children;
}

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Navigate to="/login" replace />} />

        <Route path="/login" element={<Login />} />
        <Route path="/signup" element={<Signup />} />
        <Route
          path="/dashboard"
          element={
            <RequireDemoSession>
              <Dashboard />
            </RequireDemoSession>
          }
        />

        <Route
          path="/upload/:feature"
          element={
            <RequireDemoSession>
              <EEGUpload />
            </RequireDemoSession>
          }
        />

        <Route
          path="/results"
          element={
            <RequireDemoSession>
              <Results />
            </RequireDemoSession>
          }
        />
        <Route
          path="/prediction-dashboard"
          element={
            <RequireDemoSession>
              <PredictionDashboard />
            </RequireDemoSession>
          }
        />
        <Route
          path="/avatar"
          element={
            <RequireDemoSession>
              <Avatar />
            </RequireDemoSession>
          }
        />
        <Route
          path="/voice"
          element={
            <RequireDemoSession>
              <Voice />
            </RequireDemoSession>
          }
        />
        <Route
          path="/wheelchair"
          element={
            <RequireDemoSession>
              <Wheelchair />
            </RequireDemoSession>
          }
        />
        <Route
          path="/visual"
          element={
            <RequireDemoSession>
              <Visual />
            </RequireDemoSession>
          }
        />
        <Route path="*" element={<Navigate to="/login" replace />} />
      </Routes>
    </BrowserRouter>
  );
}

export default App;