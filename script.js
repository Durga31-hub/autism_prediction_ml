document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('screening-form');
    const resultContainer = document.getElementById('result-container');
    const submitBtn = document.getElementById('submit-btn');
    const btnText = submitBtn.querySelector('.btn-text');
    const btnLoader = submitBtn.querySelector('.btn-loader');
    const closeBtn = document.getElementById('close-result');
    
    const progressBar = document.getElementById('progress-bar');
    const probText = document.getElementById('prob-text');
    const predictionText = document.getElementById('prediction-text');
    const analysisMessage = document.getElementById('analysis-message');
    const resultCard = document.querySelector('.result-card');

    let shapChartInstance = null; // Global chart reference
    
    const xaiContainer = document.getElementById('xai-container');
    const downloadBtn = document.getElementById('download-report');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();

        if (!form.checkValidity()) {
            form.reportValidity();
            return;
        }
        
        // Show loading state
        btnText.classList.add('hidden');
        btnLoader.classList.remove('hidden');
        submitBtn.disabled = true;

        try {
            const formData = new FormData(form);
            const data = {};

            formData.forEach((value, key) => {
                // Convert numerical strings to numbers
                if (key.startsWith('a') && key.length <= 3) {
                    data[key] = parseInt(value, 10);
                    // Save string for report
                    data[`${key}_str`] = value === "1" ? "Trait Present (Risk)" : "Typical Behavior";
                } else {
                    data[key] = value;
                }
            });

            let response;
            try {
                response = await fetch('/predict', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json'
                    },
                    body: JSON.stringify(data)
                });
            } catch (error) {
                console.error('Network Error:', error);
                alert('Could not reach the prediction server. Please check your connection and try again.');
                return;
            }

            const contentType = response.headers.get('content-type') || '';
            let result = null;

            if (contentType.includes('application/json')) {
                try {
                    result = await response.json();
                } catch (error) {
                    console.error('JSON Parse Error:', error);
                    alert(`Received an invalid JSON response from the server (HTTP ${response.status}).`);
                    return;
                }
            } else {
                const rawText = await response.text().catch(() => '');
                console.error(`Non-JSON response (HTTP ${response.status}):`, rawText.slice(0, 300));
                if (!response.ok) {
                    alert(`Server error (HTTP ${response.status}). Please try again later.`);
                } else {
                    alert('Received an unexpected non-JSON response from the server.');
                }
                return;
            }

            if (!response.ok || !result || result.success !== true) {
                const fallback = response.status >= 500
                    ? `Server error (HTTP ${response.status}). Please try again later.`
                    : `Request failed (HTTP ${response.status}).`;
                const message = (result && typeof result.error === 'string' && result.error.trim())
                    ? result.error
                    : fallback;
                alert(`Error: ${message}`);
                return;
            }

            try {
                showResult(result, data);
            } catch (error) {
                console.error('UI Render Error:', error);
                alert('Prediction succeeded, but an error occurred while displaying the results.');
            }
        } finally {
            // Reset button state
            btnText.classList.remove('hidden');
            btnLoader.classList.add('hidden');
            submitBtn.disabled = false;
        }
    });

    closeBtn.addEventListener('click', () => {
        resultContainer.classList.add('hidden');
        // Reset progress bar for next time
        progressBar.style.strokeDashoffset = '283';
    });

    downloadBtn.addEventListener('click', () => {
        const element = document.getElementById('medical-report-template');
        
        // Extract the raw HTML string and force it to display: block
        // By passing a raw string, html2pdf creates a clean, isolated iframe to render the PDF
        // entirely bypassing any viewport, z-index, or CSS layout bugs happening on the live screen.
        let htmlContent = element.outerHTML;
        htmlContent = htmlContent.replace('display: none;', 'display: block;');
        
        const opt = {
            margin:       10,
            filename:     'AuraScan_Clinical_Report.pdf',
            image:        { type: 'jpeg', quality: 1.0 },
            html2canvas:  { scale: 2, useCORS: true, logging: false },
            jsPDF:        { unit: 'mm', format: 'a4', orientation: 'portrait' }
        };
        
        const originalText = downloadBtn.innerHTML;
        downloadBtn.innerHTML = 'Generating PDF...';
        downloadBtn.disabled = true;
        
        html2pdf().set(opt).from(htmlContent).save().then(() => {
            downloadBtn.innerHTML = originalText;
            downloadBtn.disabled = false;
        }).catch(err => {
            console.error("PDF Generation Error:", err);
            alert("There was an issue generating the report. Please try again.");
            downloadBtn.innerHTML = originalText;
            downloadBtn.disabled = false;
        });
    });

    function showResult(resultData, formData) {
        const prob = resultData.probability * 100;
        const isPositive = resultData.prediction.toUpperCase() === 'YES';
        
        // Update text
        predictionText.textContent = isPositive ? 'ASD Characteristics Detected' : 'No ASD Characteristics Detected';
        predictionText.style.color = isPositive ? '#ef4444' : '#22c55e';
        
        analysisMessage.textContent = isPositive 
            ? 'The model indicates a high probability of Autism Spectrum traits. We recommend consulting a healthcare professional for a detailed evaluation.'
            : 'The model indicates a low probability of Autism Spectrum traits. However, if you have concerns, professional consultation is always advised.';

        probText.textContent = `${Math.round(prob)}%`;
        
        // Update Explainable AI factors if present
        if (resultData.factors && resultData.factors.length > 0) {
            // For the medical report
            const repFactors = document.getElementById('rep-factors');
            if (repFactors) repFactors.textContent = '';
            
            const labels = [];
            const dataImpacts = [];
            const backgroundColors = [];
            
            resultData.factors.forEach(factorObj => {
                const impact = Number(factorObj.impact);
                const directionLabel = impact > 0
                    ? 'Towards ASD'
                    : (impact < 0 ? 'Away from ASD' : 'Neutral');
                const formattedImpact = `${impact > 0 ? '+' : ''}${impact.toFixed(4)}`;

                labels.push(factorObj.feature);
                dataImpacts.push(impact);
                
                // Red pushes towards ASD (YES), green pushes away from ASD (NO)
                backgroundColors.push(impact > 0 ? '#ef4444' : (impact < 0 ? '#10b981' : '#94a3b8'));
                
                // Report update (safe DOM text insertion)
                if (repFactors) {
                    const repLi = document.createElement('li');
                    const strong = document.createElement('strong');
                    strong.textContent = factorObj.feature;
                    repLi.appendChild(strong);
                    repLi.appendChild(document.createTextNode(`: ${formattedImpact} (${directionLabel})`));
                    repFactors.appendChild(repLi);
                }
            });
            
            xaiContainer.classList.remove('hidden');

            const maxAbsImpact = Math.max(...dataImpacts.map(v => Math.abs(v)), 0.1);
            const axisLimit = Number((maxAbsImpact * 1.15).toFixed(2));
            
            // Draw Chart
            const ctx = document.getElementById('shapChart').getContext('2d');
            if (shapChartInstance) {
                shapChartInstance.destroy(); // Clear old chart
            }
            
            shapChartInstance = new Chart(ctx, {
                type: 'bar',
                data: {
                    labels: labels,
                    datasets: [{
                        label: 'SHAP Log-Odds Impact',
                        data: dataImpacts,
                        backgroundColor: backgroundColors,
                        borderRadius: 4
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    indexAxis: 'y', // Make it horizontal
                    plugins: {
                        legend: { display: false },
                        tooltip: {
                            callbacks: {
                                label: (context) => {
                                    const val = Number(context.raw);
                                    const dir = val > 0 ? 'Towards ASD' : (val < 0 ? 'Away from ASD' : 'Neutral');
                                    const sign = val > 0 ? '+' : '';
                                    return ` ${sign}${val.toFixed(4)} (${dir})`;
                                }
                            }
                        }
                    },
                    scales: {
                        x: {
                            min: -axisLimit,
                            max: axisLimit,
                            title: {
                                display: true,
                                text: '← Away from ASD  |  SHAP Impact (log-odds)  |  Towards ASD →',
                                color: '#94a3b8',
                                font: { family: 'Inter', size: 10 }
                            },
                            grid: {
                                color: (context) => (
                                    context.tick && context.tick.value === 0
                                        ? 'rgba(248, 250, 252, 0.5)'
                                        : 'rgba(255, 255, 255, 0.06)'
                                ),
                                lineWidth: (context) => (
                                    context.tick && context.tick.value === 0 ? 1.5 : 1
                                )
                            },
                            ticks: { color: '#94a3b8' }
                        },
                        y: {
                            grid: { display: false },
                            border: { display: false },
                            ticks: { color: '#f8fafc', font: { family: 'Inter', size: 11 } }
                        }
                    }
                }
            });
            
        } else {
            xaiContainer.classList.add('hidden');
            const repFactors = document.getElementById('rep-factors');
            if (repFactors) {
                repFactors.textContent = '';
                const emptyLi = document.createElement('li');
                emptyLi.textContent = 'No specific dominant factors identified outside normal ranges.';
                repFactors.appendChild(emptyLi);
            }
        }


        // Populate Medical Report Template
        const modelConfidence = isPositive ? prob : (100 - prob);
        document.getElementById('report-date').textContent = new Date().toLocaleDateString();
        document.getElementById('rep-sex').textContent = formData.sex === 'm' ? 'Male' : 'Female';
        document.getElementById('rep-jaundice').textContent = formData.jaundice === 'yes' ? 'Yes' : 'No';
        document.getElementById('rep-family').textContent = formData.family_asd === 'yes' ? 'Positive (Yes)' : 'None reported (No)';
        document.getElementById('rep-prediction').textContent = isPositive ? 'ASD Characteristics Detected' : 'No ASD Characteristics Detected';
        document.getElementById('rep-prediction').style.color = isPositive ? '#ef4444' : '#10b981';
        document.getElementById('rep-confidence').textContent = `${Math.round(modelConfidence)}%`;
        
        // Populate Behaviors Table
        const obsTable = document.getElementById('rep-behavioral');
        obsTable.innerHTML = '';
        const behavioralLabels = [
            "A1: Social Interaction", "A2: Shared Attention", "A3: Social Communication",
            "A4: Imagination", "A5: Repetitive Behavior", "A6: Social Interest",
            "A7: Attention to Detail", "A8: Communication Development", "A9: Play & Social Interaction", "A10: Understanding Others"
        ];
        
        for (let i = 1; i <= 10; i++) {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td style="padding: 8px; border: 1px solid #cbd5e1;">${behavioralLabels[i-1]}</td>
                <td style="padding: 8px; border: 1px solid #cbd5e1;">${formData[`a${i}_str`]}</td>
            `;
            obsTable.appendChild(tr);
        }

        // Show download button
        downloadBtn.classList.remove('hidden');
        
        // Update circle progress
        const offset = 283 - (prob / 100) * 283;
        progressBar.style.strokeDashoffset = offset;
        
        // Add status class to card
        resultCard.classList.remove('positive', 'negative');
        resultCard.classList.add(isPositive ? 'positive' : 'negative');
        
        // Show container
        resultContainer.classList.remove('hidden');
    }
});
