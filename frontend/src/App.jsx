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

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Navigate to="/login" />} />

        <Route path="/login" element={<Login />} />
        <Route path="/signup" element={<Signup />} />
        <Route path="/dashboard" element={<Dashboard />} />

        <Route path="/upload/:feature" element={<EEGUpload />} />

        <Route path="/results" element={<Results />} />
        <Route path="/prediction-dashboard" element={<PredictionDashboard />} />
        <Route path="/avatar" element={<Avatar />} />
        <Route path="/voice" element={<Voice />} />
        <Route path="/wheelchair" element={<Wheelchair />} />
        <Route path="/visual" element={<Visual />} />
      </Routes>
    </BrowserRouter>
  );
}

export default App;